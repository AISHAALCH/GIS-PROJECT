"""
A GIS and ML-Based Land Parcel Valuation System for Decision Support
Safranbolu (Karabük), Türkiye — CME434 Geographic Information Systems

Standalone Streamlit + Folium/Leaflet Web GIS application powered directly by
the project's real LightGBM backend (app/core.py), 299 TKGM-verified Safranbolu
listings, Sentinel-2 offline RGB basemap, and 30 m predicted value / price index
raster overlays. Zero external APIs are called at runtime.
"""

from __future__ import annotations

import base64
import io
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import folium
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from streamlit_folium import st_folium

# Wire up the team's shared backend modules (read-only imports; real data untouched)
ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT / "app"
SRC_DIR = ROOT / "src"
for _p in (str(APP_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import core  # noqa: E402
from config import FIGS, MODELS, PROCESSED, ROOT as CFG_ROOT  # noqa: E402

# ---------------------------------------------------------------------------
# Page Configuration, Persistent Sidebar & Mandatory Disclaimer
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Safranbolu Land Valuation DSS | CME434",
    page_icon=":material/map:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 1. Persistent Sidebar (shown on every page)
with st.sidebar:
    st.markdown("### :material/school: CME434 - GIS Final Project")
    st.markdown("**Karabük University**")
    st.caption("Department of Computer Engineering")
    st.divider()
    st.markdown("**Project Title:**")
    st.write("A GIS and ML-Based Land Parcel Valuation System for Decision Support")
    st.divider()
    st.markdown("**Group Members:**")
    st.markdown("""
    - **Hala Afana** — `2310213511`
    - **Leyan Mamou** — `2110213619`
    - **Aisha Alchihabi** — `2210213595`
    """)
    st.markdown("**Supervisor:**")
    st.write("Dr. Öğr. Üyesi Sohaib K. M. Abujayyab")

# 2. Mandatory Disclaimer Banner (shown at the top of every page)
st.warning(
    "**Disclaimer:** Results shown in this application are for guidance only "
    "and do NOT constitute an official appraisal by a licensed valuation expert.",
    icon=":material/info:",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.0rem;
        padding-bottom: 2rem;
    }
    /* Unified calm Slate-Teal monochrome styling for all Material icons */
    span[data-testid="stIconMaterial"],
    .stMarkdown span[data-testid="stIconMaterial"],
    [data-testid="stSidebar"] span[data-testid="stIconMaterial"] {
        color: #356070 !important;
        vertical-align: middle;
    }
    button[kind="primary"] span[data-testid="stIconMaterial"] {
        color: #ffffff !important;
    }
    button[kind="secondary"] span[data-testid="stIconMaterial"] {
        color: #356070 !important;
    }
    .header-card {
        background: linear-gradient(135deg, #12324a 0%, #1e4b63 60%, #2f697d 100%);
        color: #f8fafc;
        padding: 1rem 1.35rem;
        border-radius: 12px;
        margin-bottom: 0.75rem;
        box-shadow: 0 4px 14px rgba(18, 50, 74, 0.16);
    }
    .header-title {
        font-size: 1.3rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.3;
    }
    .header-subtitle {
        font-size: 0.87rem;
        opacity: 0.92;
        margin-top: 0.25rem;
    }
    .mode-pill-real {
        display: inline-block;
        background: #e3f5ee;
        color: #145a44;
        border: 1px solid #7fc5ac;
        padding: 0.18rem 0.7rem;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }
    .verdict-under {
        background: #eef8f3;
        border: 1.5px solid #4fa37f;
        border-left: 5px solid #1a9850;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        color: #124d31;
    }
    .verdict-fair {
        background: #eff5fb;
        border: 1.5px solid #6b96c4;
        border-left: 5px solid #4575b4;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        color: #1a3b5c;
    }
    .verdict-over {
        background: #fdf0ef;
        border: 1.5px solid #d97a74;
        border-left: 5px solid #d73027;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        color: #7c1f1a;
    }
    .info-card {
        background: #f8fafc;
        border: 1px solid #dce5ec;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.65rem;
    }
    .badge-pill {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        color: #ffffff;
    }
    .inline-svg {
        display: inline-block;
        vertical-align: -2px;
        margin-right: 6px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Constants, Colors & Formatting Helpers
# ---------------------------------------------------------------------------
CLASS_COLORS: Dict[str, str] = {
    "underpriced": "#1a9850",
    "fair": "#4575b4",
    "overpriced": "#d73027",
    "unknown": "#94a3b8",
}

MAGMA_STOPS = ["#fcfdbf", "#fc8961", "#b73779", "#51127c", "#000004"]

NAV_OPTIONS: List[str] = [
    ":material/map: Valuation Map & Price Index",
    ":material/balance: Fair-Price Check (Buyers)",
    ":material/workspace_premium: Search & Best-Value Listings",
    ":material/tune: What-If Scenarios",
    ":material/upload_file: Upload & Retrain Model",
    ":material/analytics: Model & Spatial Analysis",
    ":material/download: Download Results & About",
]

SAFRANBOLU_DEFAULT_CENTER = (41.2508, 32.6930)


def fmt_tl(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v):,.0f} TL"


def fmt_tl_m2(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v):,.0f} TL/m²"


def color_ramp_log(v: float, lo: float = 100.0, hi: float = 15000.0) -> str:
    if not np.isfinite(v) or v <= 0:
        return "#94a3b8"
    t = (math.log10(max(v, 1.0)) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    t = max(0.0, min(0.999, t))
    return MAGMA_STOPS[int(t * len(MAGMA_STOPS))]


def _inline_svg_pin(color: str = "#356070", size: int = 16) -> str:
    return (
        f'<svg class="inline-svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        f'<path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/></svg>'
    )


def _inline_svg_target(color: str = "#356070", size: int = 16) -> str:
    return (
        f'<svg class="inline-svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        f'<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="3"/>'
        f'<line x1="12" y1="2" x2="12" y2="5"/><line x1="12" y1="19" x2="12" y2="22"/>'
        f'<line x1="2" y1="12" x2="5" y2="12"/><line x1="19" y1="12" x2="22" y2="12"/></svg>'
    )


def _folium_calm_pin(color: str = "#356070", label: str = "") -> folium.DivIcon:
    """Minimalist SVG pin or numbered circular badge for Leaflet markers."""
    if label:
        html = (
            f'<div style="width:26px;height:26px;border-radius:50%;'
            f'background:{color};border:2px solid #ffffff;'
            f'box-shadow:0 2px 6px rgba(15,23,42,0.32);'
            f'color:#ffffff;font-family:Segoe UI,Arial,sans-serif;'
            f'font-size:11px;font-weight:700;display:flex;'
            f'align-items:center;justify-content:center;">{label}</div>'
        )
        return folium.DivIcon(html=html, icon_size=(26, 26), icon_anchor=(13, 13))

    svg = (
        f'<svg width="26" height="34" viewBox="0 0 26 34" xmlns="http://www.w3.org/2000/svg" '
        f'style="filter:drop-shadow(0 2px 4px rgba(15,23,42,0.3));">'
        f'<path d="M13 1C6.9 1 2 5.9 2 12c0 8.2 11 20 11 20s11-11.8 11-20C24 5.9 19.1 1 13 1z" '
        f'fill="{color}" stroke="#ffffff" stroke-width="2"/>'
        f'<circle cx="13" cy="12" r="4.2" fill="#ffffff"/>'
        f'</svg>'
    )
    return folium.DivIcon(html=svg, icon_size=(26, 34), icon_anchor=(13, 32))


# ---------------------------------------------------------------------------
# Backend Bootstrap & Fast In-Memory Overlay Encoding (Read-Only on Disk)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Safranbolu LightGBM model & 30 m spatial layers...")
def init_backend() -> Dict[str, Any]:
    """Initialize app/core.py once (strictly read-only when outputs exist)."""
    if not core.STATE:
        core.load()
    return core.STATE


@st.cache_data(show_spinner=False)
def encode_overlay_data_uri(
    img_path_str: str,
    mtime: float,
    max_dim: int = 1024,
    prefer_lossy: bool = False,
) -> str:
    """
    Encode a local PNG raster overlay into a compact WebP base64 data URI in memory
    (preserving full alpha transparency) for instant Leaflet rendering inside Streamlit.
    NEVER modifies files on disk.
    """
    p = Path(img_path_str)
    with Image.open(p) as im:
        w, h = im.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            im = im.resize(
                (max(1, int(w * scale)), max(1, int(h * scale))),
                Image.Resampling.BILINEAR,
            )
        buf = io.BytesIO()
        try:
            im.save(
                buf,
                format="WEBP",
                quality=76 if prefer_lossy else 84,
                method=4,
            )
            mime = "image/webp"
        except Exception:
            im.save(buf, format="PNG", optimize=True)
            mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def get_overlay_uri(rel_url: str, prefer_jpeg: bool = False) -> Tuple[Optional[str], Path]:
    """Resolve an overlay relative URL under app/static/ into a cached data URI."""
    full_path = APP_DIR / "static" / rel_url
    if not full_path.exists():
        return None, full_path
    return (
        encode_overlay_data_uri(
            str(full_path),
            mtime=full_path.stat().st_mtime,
            max_dim=1024,
            prefer_lossy=prefer_jpeg,
        ),
        full_path,
    )


def get_listings_df() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / "listing_predictions.csv")
    return df


# ---------------------------------------------------------------------------
# Persistent Header & Sidebar Controls
# ---------------------------------------------------------------------------
def render_chrome(state: Dict[str, Any]) -> Tuple[str, bool]:
    meta = state["meta"]
    metrics = meta.get("metrics", {})
    overlays = state["overlays"]

    with st.sidebar:
        st.divider()
        st.markdown("### :material/explore: Navigation")
        page = st.radio(
            "Select Module",
            options=NAV_OPTIONS,
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("### :material/layers: Map Basemap")
        use_osm = st.toggle(
            "Optional Online Basemap (OpenStreetMap)",
            value=False,
            help=(
                "OFF = 100% offline mode using the local Sentinel-2 RGB satellite image "
                "and 30 m predicted value / price index overlays. "
                "ON = adds optional OpenStreetMap street tiles underneath."
            ),
        )
        if not use_osm:
            st.caption("Offline mode: local Sentinel-2 RGB (2026-10-22) + 30 m rasters.")
        else:
            st.caption("Optional OpenStreetMap tiles enabled alongside local layers.")

        st.divider()
        st.markdown("### :material/analytics: Active Model Status")
        st.caption(
            f"**Mode:** Real Data Mode  \n"
            f"**Model:** `{meta.get('model', 'LightGBM')}` `{meta.get('version', 'v1')}`  \n"
            f"**Updated:** {meta.get('date', '—')}  \n"
            f"**Listings:** {meta.get('n_train', 299):,} verified parcels  \n"
            f"**R² (log):** `{metrics.get('R2_log', 0.0):.3f}` | **R²:** `{metrics.get('R2', 0.0):.3f}`  \n"
            f"**RMSE:** `{metrics.get('RMSE_TL_m2', 0.0):,.0f} TL/m²`  \n"
            f"**Median (Index=100):** `{overlays.get('median_tl_m2', 0.0):,.0f} TL/m²`"
        )

    st.markdown(
        f"""
        <div class="header-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div class="header-title">A GIS and ML-Based Land Parcel Valuation System for Decision Support</div>
                <div><span class="mode-pill-real">● REAL DATA MODE — {meta.get('model', 'LightGBM').upper()} {meta.get('version', 'v1').upper()}</span></div>
            </div>
            <div class="header-subtitle">
                Study Area: Safranbolu (Karabük), Türkiye &nbsp;|&nbsp; CME434 Geographic Information Systems, Karabük University &nbsp;|&nbsp; Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab
            </div>
            <div style="font-size:0.78rem; opacity:0.86; margin-top:4px;">
                299 TKGM-verified listings · 27 spatial/remote-sensing/OSM features · 30 m Sentinel-2 RGB &amp; LightGBM overlays · 100% standalone local backend
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return page, use_osm


# ---------------------------------------------------------------------------
# Leaflet / Folium Map Builder (Matches Coworker's Exact Layers & Legend)
# ---------------------------------------------------------------------------
def _add_coworker_legend(m: folium.Map, overlays: Dict[str, Any]) -> None:
    ix = overlays["index"]
    val = overlays["value"]
    med = overlays["median_tl_m2"]

    ix_rows = "".join(
        f'<div><span style="display:inline-block;width:14px;height:10px;background:{col};'
        f'border-radius:2px;margin-right:6px;vertical-align:middle;"></span>{lab}</div>'
        for lab, col in zip(ix["labels"], ix["colors"])
    )
    cls_rows = "".join(
        f'<div><span style="display:inline-block;width:10px;height:10px;background:{col};'
        f'border-radius:50%;margin-right:7px;vertical-align:middle;border:1px solid #222;"></span>{name}</div>'
        for name, col in list(CLASS_COLORS.items())[:3]
    )

    legend_html = f"""
    <div style="
        position: fixed;
        bottom: 22px;
        right: 16px;
        z-index: 9999;
        background: rgba(255, 255, 255, 0.94);
        border: 1px solid #cbd5e1;
        border-radius: 9px;
        padding: 8px 11px;
        font-family: 'Segoe UI', Arial, sans-serif;
        font-size: 11.5px;
        line-height: 1.35;
        color: #0f172a;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.18);
        min-width: 195px;
    ">
        <div style="font-weight:700;color:#12324a;">Price Index <span style="font-weight:400;">(median = 100)</span></div>
        <div style="font-size:10.5px;color:#475569;margin-bottom:4px;">Study-area median: <b>{med:,.0f} TL/m²</b></div>
        {ix_rows}
        <hr style="margin:5px 0;border:0;border-top:1px solid #e2e8f0;"/>
        <div style="font-weight:700;color:#12324a;">Predicted Value (TL/m²)</div>
        <div style="height:10px;width:100%;border-radius:3px;margin:3px 0;
            background:linear-gradient(to right,#fcfdbf,#fc8961,#b73779,#51127c,#000004);"></div>
        <div style="display:flex;justify-content:space-between;font-size:10.5px;color:#475569;">
            <span>{val['vmin']:,.0f}</span><span>{val['vmax']:,.0f}</span>
        </div>
        <hr style="margin:5px 0;border:0;border-top:1px solid #e2e8f0;"/>
        <div style="font-weight:700;color:#12324a;margin-bottom:2px;">Listings (±15% Fair Band)</div>
        {cls_rows}
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))


def build_base_leaflet_map(
    state: Dict[str, Any],
    use_osm: bool,
    show_s2: bool = True,
    show_index: bool = True,
    show_value: bool = False,
    center: Tuple[float, float] = SAFRANBOLU_DEFAULT_CENTER,
    zoom: int = 11,
    add_legend: bool = True,
) -> folium.Map:
    """Build a Leaflet map with Sentinel-2 RGB, 30 m Price Index, 30 m Value & Safranbolu boundary."""
    m = folium.Map(
        location=[center[0], center[1]],
        zoom_start=zoom,
        tiles="OpenStreetMap" if use_osm else None,
        control_scale=True,
        prefer_canvas=True,
    )
    if not use_osm:
        m.get_root().header.add_child(
            folium.Element(
                "<style>.leaflet-container { background: #e8eef3 !important; }</style>"
            )
        )

    ov = state["overlays"]

    # 1. Sentinel-2 RGB offline satellite basemap
    s2_uri, _ = get_overlay_uri(ov["s2"]["url"], prefer_jpeg=True)
    if s2_uri:
        folium.raster_layers.ImageOverlay(
            name="Sentinel-2 RGB 2026-10-22 (offline basemap)",
            image=s2_uri,
            bounds=ov["s2"]["bounds"],
            opacity=1.0,
            interactive=False,
            cross_origin=False,
            zindex=1,
            show=show_s2,
        ).add_to(m)

    # 2. 30 m Predicted Land Value (TL/m²)
    val_uri, _ = get_overlay_uri(ov["value"]["url"], prefer_jpeg=False)
    if val_uri:
        folium.raster_layers.ImageOverlay(
            name="Predicted land value (TL/m², 30 m)",
            image=val_uri,
            bounds=ov["value"]["bounds"],
            opacity=0.76,
            interactive=False,
            cross_origin=False,
            zindex=2,
            show=show_value,
        ).add_to(m)

    # 3. 30 m Land Price Index (median = 100)
    idx_uri, _ = get_overlay_uri(ov["index"]["url"], prefer_jpeg=False)
    if idx_uri:
        folium.raster_layers.ImageOverlay(
            name="Land price index (median = 100, 30 m)",
            image=idx_uri,
            bounds=ov["index"]["bounds"],
            opacity=0.76,
            interactive=False,
            cross_origin=False,
            zindex=3,
            show=show_index,
        ).add_to(m)

    # 4. Safranbolu District Boundary
    folium.GeoJson(
        state["boundary"],
        name="Safranbolu District Boundary",
        style_function=lambda _: {
            "color": "#111827",
            "weight": 2.0,
            "fillOpacity": 0.0,
        },
        tooltip="Safranbolu District Study Area",
    ).add_to(m)

    if add_legend:
        _add_coworker_legend(m, ov)
    return m


def _listing_popup_html(row: Any) -> str:
    cls = str(row.value_class)
    col = CLASS_COLORS.get(cls, "#94a3b8")
    mah = row.mahalle_koy if pd.notna(row.mahalle_koy) else "—"
    dt_str = row.ilan_tarihi if pd.notna(row.ilan_tarihi) else "—"
    return (
        f"<div style='font-family:Segoe UI,Arial,sans-serif;font-size:12px;min-width:225px;line-height:1.45;'>"
        f"<strong style='color:#12324a;'>Listing {row.ilan_no}</strong> · {mah}<br/>"
        f"<b>İmar:</b> {row.imar} · <b>Area:</b> {row.area_m2:,.0f} m²<br/>"
        f"<b>Asking:</b> {row.fiyat_tl:,.0f} TL ({row.unit_tl_m2:,.0f} TL/m²)<br/>"
        f"<b>Predicted (Spatial CV):</b> {row.pred_cv_tl_m2:,.0f} TL/m²<br/>"
        f"<b>Predicted (Final Model):</b> {row.pred_tl_m2:,.0f} TL/m² · Index <b>{row.price_index:.1f}</b><br/>"
        f"<b>Asking ÷ Predicted:</b> {row.ratio:.2f} "
        f"<span style='display:inline-block;padding:1px 7px;border-radius:10px;background:{col};color:#fff;font-weight:700;font-size:11px;'>{cls}</span><br/>"
        f"<span style='color:#64748b;font-size:11px;'>Date: {dt_str}</span>"
        f"</div>"
    )


# ---------------------------------------------------------------------------
# PAGE 1: Interactive Valuation Map & Price Index (Explore + Filter)
# ---------------------------------------------------------------------------
def page_valuation_map(state: Dict[str, Any], use_osm: bool) -> None:
    st.subheader(":material/map: Interactive Valuation Map & 30 m Land Price Index")
    df = get_listings_df()
    ov = state["overlays"]

    # Layer & Filter Controls
    c1, c2, c3, c4 = st.columns([1.4, 1.1, 1.1, 1.3])
    with c1:
        imar_sel = st.multiselect(
            "Filter by İmar Durumu",
            options=core.IMAR_CLASSES,
            default=core.IMAR_CLASSES,
        )
    with c2:
        cls_sel = st.multiselect(
            "Value Class (±15% Band)",
            options=["underpriced", "fair", "overpriced"],
            default=["underpriced", "fair", "overpriced"],
        )
    with c3:
        color_mode = st.selectbox(
            "Color Listings By",
            options=["Value Class", "Asking TL/m²", "Predicted TL/m²"],
            index=0,
        )
    with c4:
        raster_choice = st.selectbox(
            "Active 30 m Raster Overlay",
            options=[
                "Land Price Index (Median = 100)",
                "Predicted Land Value (TL/m²)",
                "Sentinel-2 RGB Only",
            ],
            index=0,
        )

    filtered = df[df["imar"].isin(imar_sel) & df["value_class"].isin(cls_sel)].copy()

    # Summary Metrics
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Displayed Listings", f"{len(filtered):,} / {len(df):,}")
    k2.metric("Study-Area Median (Index = 100)", fmt_tl_m2(ov["median_tl_m2"]))
    k3.metric(
        "Median Asking (Filtered)",
        fmt_tl_m2(float(filtered["unit_tl_m2"].median())) if not filtered.empty else "—",
    )
    k4.metric(
        "Underpriced / Fair / Overpriced",
        f"{int((filtered['value_class'] == 'underpriced').sum())} / "
        f"{int((filtered['value_class'] == 'fair').sum())} / "
        f"{int((filtered['value_class'] == 'overpriced').sum())}",
    )

    map_col, panel_col = st.columns([2.25, 1.05], gap="medium")

    with panel_col:
        st.markdown("#### :material/search: Point & Listing Inspector")
        listing_opts = ["(Click map or pick a listing...)"] + [
            f"{r.ilan_no} — {r.mahalle_koy if pd.notna(r.mahalle_koy) else 'Safranbolu'} ({r.imar}, {r.area_m2:,.0f} m²)"
            for r in filtered.itertuples()
        ]
        chosen_lbl = st.selectbox("Inspect Existing Listing", listing_opts)
        selected_id = chosen_lbl.split(" — ")[0] if chosen_lbl != listing_opts[0] else None

        with st.expander("Parcel Settings for Map Click Prediction", expanded=False, icon=":material/tune:"):
            ex_imar = st.selectbox(
                "İmar Durumu",
                options=core.IMAR_CLASSES,
                index=core.IMAR_CLASSES.index("Arsa") if "Arsa" in core.IMAR_CLASSES else 0,
                key="ex_imar",
            )
            ex_area = st.number_input("Area (m²)", min_value=50.0, max_value=100000.0, value=1000.0, step=100.0, key="ex_area")
            ex_emsal = st.number_input("Emsal (KAKS)", min_value=0.0, max_value=5.0, value=0.0, step=0.05, key="ex_emsal")
            ex_gabari = st.number_input("Gabari (m)", min_value=0.0, max_value=50.0, value=0.0, step=0.5, key="ex_gabari")
            ex_hisseli = st.selectbox("Hisseli Tapu?", options=[0, 1], format_func=lambda x: "No (Müstakil)" if x == 0 else "Yes (Hisseli)", key="ex_hisseli")

    clicked_coord: Optional[Tuple[float, float]] = st.session_state.get("explore_clicked_coord")

    with map_col:
        m = build_base_leaflet_map(
            state=state,
            use_osm=use_osm,
            show_s2=True,
            show_index=(raster_choice == "Land Price Index (Median = 100)"),
            show_value=(raster_choice == "Predicted Land Value (TL/m²)"),
            center=(41.295, 32.775),
            zoom=11,
            add_legend=True,
        )

        # Add real listing markers
        pts_group = folium.FeatureGroup(name="Real Listings (299 parcels)", show=True)
        for row in filtered.itertuples():
            is_sel = selected_id is not None and str(row.ilan_no) == str(selected_id)
            if color_mode == "Asking TL/m²":
                fill_col = color_ramp_log(float(row.unit_tl_m2))
            elif color_mode == "Predicted TL/m²":
                fill_col = color_ramp_log(float(row.pred_tl_m2))
            else:
                fill_col = CLASS_COLORS.get(str(row.value_class), "#94a3b8")

            folium.CircleMarker(
                location=[float(row.latitude), float(row.longitude)],
                radius=9.5 if is_sel else 5.5,
                color="#12324a" if is_sel else "#222222",
                weight=2.8 if is_sel else 1.0,
                fill=True,
                fill_color="#ffd27a" if is_sel else fill_col,
                fill_opacity=0.95 if is_sel else 0.90,
                tooltip=(
                    f"{row.ilan_no} | {row.mahalle_koy} ({row.imar}) | "
                    f"Ask: {row.unit_tl_m2:,.0f} | Pred(CV): {row.pred_cv_tl_m2:,.0f} TL/m² | {row.value_class}"
                ),
                popup=folium.Popup(_listing_popup_html(row), max_width=310),
            ).add_to(pts_group)
        pts_group.add_to(m)

        if clicked_coord is not None:
            folium.Marker(
                location=[clicked_coord[0], clicked_coord[1]],
                tooltip=f"Selected Point ({clicked_coord[0]:.5f}, {clicked_coord[1]:.5f})",
                icon=_folium_calm_pin("#356070"),
            ).add_to(m)

        folium.LayerControl(collapsed=True).add_to(m)
        map_out = st_folium(
            m,
            height=565,
            use_container_width=True,
            returned_objects=["last_clicked", "last_object_clicked"],
            key="real_valuation_map",
        )

    # Handle click events (listing click or arbitrary map location click)
    clicked_obj = map_out.get("last_object_clicked") if map_out else None
    clicked_pt = map_out.get("last_clicked") if map_out else None

    matched_row: Optional[pd.Series] = None
    if selected_id is not None:
        sub = filtered[filtered["ilan_no"].astype(str) == str(selected_id)]
        if not sub.empty:
            matched_row = sub.iloc[0]
    elif clicked_obj and clicked_obj.get("lat") is not None:
        clat, clon = float(clicked_obj["lat"]), float(clicked_obj["lng"])
        d_deg = np.hypot(filtered["latitude"] - clat, filtered["longitude"] - clon)
        if not d_deg.empty and float(d_deg.min()) < 0.0008:
            matched_row = filtered.loc[d_deg.idxmin()]

    with panel_col:
        if matched_row is not None:
            cls = str(matched_row["value_class"])
            col = CLASS_COLORS.get(cls, "#94a3b8")
            st.markdown(
                f"""
                <div class="info-card">
                    <div style="font-weight:700;font-size:1.02rem;color:#12324a;">
                        {_inline_svg_pin('#356070', 16)}Listing {matched_row['ilan_no']} — {matched_row['mahalle_koy']}
                    </div>
                    <div style="font-size:0.84rem;color:#475569;margin-bottom:8px;">
                        {matched_row['imar']} · {matched_row['area_m2']:,.0f} m² · Date: {matched_row['ilan_tarihi']}
                    </div>
                    <div><strong>Asking Price:</strong> {fmt_tl(matched_row['fiyat_tl'])} ({fmt_tl_m2(matched_row['unit_tl_m2'])})</div>
                    <div><strong>Predicted (Spatial CV):</strong> {fmt_tl_m2(matched_row['pred_cv_tl_m2'])}</div>
                    <div><strong>Predicted (Final Model):</strong> {fmt_tl_m2(matched_row['pred_tl_m2'])}</div>
                    <div><strong>Land Price Index:</strong> <b>{matched_row['price_index']:.1f}</b> (median = 100)</div>
                    <div style="margin-top:6px;">
                        <strong>Asking ÷ Predicted:</strong> <b>{matched_row['ratio']:.2f}x</b> &nbsp;
                        <span class="badge-pill" style="background:{col};">{cls.upper()}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            # Show full 30 m spatial features sampled at this parcel
            try:
                pt_info = core.predict_point(
                    float(matched_row["latitude"]),
                    float(matched_row["longitude"]),
                    {
                        "imar": str(matched_row["imar"]),
                        "area_m2": float(matched_row["area_m2"]),
                        "emsal": 0.0,
                        "gabari_m": 0.0,
                        "hisseli": 0,
                    },
                )
                f = pt_info["features"]
                feat_tbl = pd.DataFrame(
                    [
                        ("Safranbolu Centre", f"{f['dist_centre'] / 1000:.2f} km"),
                        ("Karabük Centre", f"{f['dist_karabuk'] / 1000:.2f} km"),
                        ("Main Road", f"{f['dist_main_road']:,.0f} m"),
                        ("School / Hospital", f"{f['dist_schools']:,.0f} / {f['dist_hospitals']:,.0f} m"),
                        ("Transit / Park", f"{f['dist_transit']:,.0f} / {f['dist_parks']:,.0f} m"),
                        ("Elevation / Slope", f"{f['elevation']:,.0f} m / {f['slope']:.1f}°"),
                        ("NDVI / NDBI / MNDWI", f"{f['ndvi']:.2f} / {f['ndbi']:.2f} / {f['mndwi']:.2f}"),
                        ("Built-up Share (330 m)", f"{f['built_share_wc'] * 100:.1f} %"),
                    ],
                    columns=["30 m Feature", "Value"],
                )
                st.dataframe(feat_tbl, width="stretch", hide_index=True)
            except Exception:
                pass

        elif clicked_pt and clicked_pt.get("lat") is not None:
            clat, clon = float(clicked_pt["lat"]), float(clicked_pt["lng"])
            st.session_state["explore_clicked_coord"] = (clat, clon)
            try:
                res = core.predict_point(
                    clat,
                    clon,
                    {
                        "imar": ex_imar,
                        "area_m2": float(ex_area),
                        "emsal": float(ex_emsal),
                        "gabari_m": float(ex_gabari),
                        "hisseli": int(ex_hisseli),
                    },
                )
                f = res["features"]
                st.markdown(
                    f"""
                    <div class="info-card">
                        <div style="font-weight:700;font-size:1.0rem;color:#12324a;">
                            {_inline_svg_target('#356070', 16)}Clicked Location Prediction
                        </div>
                        <div style="font-size:0.81rem;color:#475569;margin-bottom:8px;">
                            Lat {clat:.5f}, Lon {clon:.5f} · Model {res['model_version']}
                        </div>
                        <div style="font-size:1.3rem;font-weight:800;color:#12324a;">{fmt_tl_m2(res['pred_tl_m2'])}</div>
                        <div>≈ <strong>{fmt_tl(res['pred_total_tl'])}</strong> for {ex_area:,.0f} m² ({ex_imar})</div>
                        <div><strong>Land Price Index:</strong> <b>{res['price_index']:.1f}</b> (median = 100)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                feat_tbl = pd.DataFrame(
                    [
                        ("Safranbolu Centre", f"{f['dist_centre'] / 1000:.2f} km"),
                        ("Karabük Centre", f"{f['dist_karabuk'] / 1000:.2f} km"),
                        ("Main Road", f"{f['dist_main_road']:,.0f} m"),
                        ("School / Hospital", f"{f['dist_schools']:,.0f} / {f['dist_hospitals']:,.0f} m"),
                        ("Transit / Park", f"{f['dist_transit']:,.0f} / {f['dist_parks']:,.0f} m"),
                        ("Elevation / Slope", f"{f['elevation']:,.0f} m / {f['slope']:.1f}°"),
                        ("NDVI / NDBI / MNDWI", f"{f['ndvi']:.2f} / {f['ndbi']:.2f} / {f['mndwi']:.2f}"),
                        ("Built-up Share (330 m)", f"{f['built_share_wc'] * 100:.1f} %"),
                    ],
                    columns=["30 m Feature", "Value"],
                )
                st.dataframe(feat_tbl, width="stretch", hide_index=True)
            except ValueError as exc:
                st.warning(str(exc), icon=":material/info:")
        else:
            st.info(
                "Click **anywhere inside Safranbolu** on the map for an instant 30 m LightGBM prediction, "
                "click any **listing dot**, or pick a listing from the selector above.",
                icon=":material/touch_app:",
            )


# ---------------------------------------------------------------------------
# PAGE 2: Fair-Price Check (For Buyers)
# ---------------------------------------------------------------------------
def page_fair_price(state: Dict[str, Any], use_osm: bool) -> None:
    st.subheader(":material/balance: Fair-Price Check (For Buyers)")
    st.caption(
        "Check whether an asking price is **Underpriced** (< −15%), **Fair** (within ±15%), "
        "or **Overpriced** (> +15%) relative to the local LightGBM model."
    )
    df = get_listings_df()

    mode = st.radio(
        "Evaluation Mode",
        options=["Check an Existing Safranbolu Listing", "Enter Custom Parcel Location & Details"],
        horizontal=True,
    )

    result: Optional[Dict[str, Any]] = None
    title_str = ""

    if mode == "Check an Existing Safranbolu Listing":
        opts = [
            f"{r.ilan_no} | {r.mahalle_koy} | {r.imar} | {r.area_m2:,.0f} m² | Ask: {r.fiyat_tl:,.0f} TL"
            for r in df.itertuples()
        ]
        chosen = st.selectbox("Select Listing", opts)
        lid = chosen.split(" | ")[0]
        row = df[df["ilan_no"].astype(str) == lid].iloc[0]

        # Use out-of-fold spatial CV prediction for collected listings (zero data leakage!)
        pred_unit = float(row["pred_cv_tl_m2"])
        pred_total = round(pred_unit * float(row["area_m2"]))
        asking_total = float(row["fiyat_tl"])
        asking_unit = float(row["unit_tl_m2"])
        ratio = float(row["ratio"])
        vcls = str(row["value_class"])
        title_str = f"Listing {row['ilan_no']} — {row['mahalle_koy']} ({row['imar']})"
        result = {
            "lat": float(row["latitude"]),
            "lon": float(row["longitude"]),
            "area_m2": float(row["area_m2"]),
            "asking_total_tl": asking_total,
            "asking_tl_m2": asking_unit,
            "pred_total_tl": pred_total,
            "pred_tl_m2": pred_unit,
            "fair_range_tl": [round(pred_total * 0.85), round(pred_total * 1.15)],
            "ratio": ratio,
            "value_class": vcls,
            "price_index": float(row["price_index"]),
            "note": "Evaluated with out-of-fold Spatial Block CV prediction.",
        }
    else:
        c1, c2 = st.columns(2)
        with c1:
            lat = st.number_input("Latitude (WGS84)", value=41.25080, min_value=41.05, max_value=41.60, format="%.5f", step=0.002)
            lon = st.number_input("Longitude (WGS84)", value=32.69300, min_value=32.45, max_value=33.10, format="%.5f", step=0.002)
            imar = st.selectbox("İmar Durumu", options=core.IMAR_CLASSES, index=core.IMAR_CLASSES.index("Arsa") if "Arsa" in core.IMAR_CLASSES else 0)
            hisseli = st.selectbox("Hisseli Tapu?", options=[0, 1], format_func=lambda x: "No (Müstakil)" if x == 0 else "Yes (Hisseli)")
        with c2:
            area_m2 = st.number_input("Area (m²)", min_value=50.0, max_value=200000.0, value=1000.0, step=50.0)
            asking_total = st.number_input("Asking Total Price (TL)", min_value=50000.0, max_value=500_000_000.0, value=1_500_000.0, step=100_000.0)
            emsal = st.number_input("Emsal (KAKS)", min_value=0.0, max_value=5.0, value=0.0, step=0.05)
            gabari = st.number_input("Gabari (m)", min_value=0.0, max_value=50.0, value=0.0, step=0.5)

        try:
            r = core.fair_price(
                lat,
                lon,
                {"imar": imar, "area_m2": float(area_m2), "emsal": float(emsal), "gabari_m": float(gabari), "hisseli": int(hisseli)},
                float(asking_total),
            )
            title_str = f"Custom Parcel ({imar}, {area_m2:,.0f} m²)"
            result = {
                "lat": lat,
                "lon": lon,
                "area_m2": float(area_m2),
                "asking_total_tl": float(r["asking_total_tl"]),
                "asking_tl_m2": float(r["asking_tl_m2"]),
                "pred_total_tl": float(r["pred_total_tl"]),
                "pred_tl_m2": float(r["pred_tl_m2"]),
                "fair_range_tl": r["fair_range_tl"],
                "ratio": float(r["ratio"]),
                "value_class": str(r["value_class"]),
                "price_index": float(r["price_index"]),
                "note": f"Predicted locally from 30 m feature layers (Model {r['model_version']}).",
            }
        except ValueError as exc:
            st.error(str(exc), icon=":material/error:")
            return

    if result is None:
        return

    st.divider()
    vcls = result["value_class"]
    pct = (result["ratio"] - 1.0) * 100.0
    verdict_css = {"underpriced": "verdict-under", "fair": "verdict-fair", "overpriced": "verdict-over"}.get(vcls, "verdict-fair")
    direction = "above" if pct >= 0 else "below"

    st.markdown(
        f"""
        <div class="{verdict_css}">
            <div style="font-size:1.22rem;font-weight:800;">{vcls.upper()} — {abs(pct):.1f}% {direction} model estimate</div>
            <div style="margin-top:4px;font-size:0.94rem;">
                <strong>{title_str}</strong> · Fair Valuation Range (±15%):
                <strong>{fmt_tl(result['fair_range_tl'][0])} – {fmt_tl(result['fair_range_tl'][1])}</strong>
            </div>
            <div style="margin-top:3px;font-size:0.83rem;opacity:0.88;">
                Land Price Index: <strong>{result['price_index']:.1f}</strong> &nbsp;|&nbsp; {result['note']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2_c, m3, m4 = st.columns(4)
    m1.metric("Asking Unit Price", fmt_tl_m2(result["asking_tl_m2"]))
    m2_c.metric("Predicted Unit Price", fmt_tl_m2(result["pred_tl_m2"]))
    m3.metric("Asking ÷ Predicted", f"{result['ratio']:.2f}x", delta=f"{pct:+.1f}%", delta_color="off")
    m4.metric("Asking Total Price", fmt_tl(result["asking_total_tl"]), delta=f"Pred: {fmt_tl(result['pred_total_tl'])}", delta_color="off")

    chart_col, mini_col = st.columns([1.15, 1.0], gap="medium")
    with chart_col:
        comp_df = pd.DataFrame(
            [
                {"Category": "Fair Band Low (-15%)", "TL/m²": result["pred_tl_m2"] * 0.85, "Color": "#9fb3c2"},
                {"Category": "Model Predicted", "TL/m²": result["pred_tl_m2"], "Color": "#356070"},
                {"Category": "Fair Band High (+15%)", "TL/m²": result["pred_tl_m2"] * 1.15, "Color": "#9fb3c2"},
                {"Category": "Asking Price", "TL/m²": result["asking_tl_m2"], "Color": CLASS_COLORS.get(vcls, "#4575b4")},
            ]
        )
        bar = (
            alt.Chart(comp_df)
            .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
            .encode(
                y=alt.Y("Category:N", sort=None, title=""),
                x=alt.X("TL/m²:Q", title="Unit Price (TL/m²)"),
                color=alt.Color("Color:N", scale=None, legend=None),
                tooltip=["Category", alt.Tooltip("TL/m²:Q", format=",.0f")],
            )
            .properties(height=270, title="Asking Price vs. ±15% Fair Valuation Band")
        )
        st.altair_chart(bar, width="stretch")

    with mini_col:
        mini = build_base_leaflet_map(
            state=state,
            use_osm=use_osm,
            show_s2=True,
            show_index=True,
            show_value=False,
            center=(result["lat"], result["lon"]),
            zoom=13,
            add_legend=False,
        )
        folium.Marker(
            location=[result["lat"], result["lon"]],
            tooltip=f"{title_str} | {vcls.upper()} ({pct:+.1f}%)",
            icon=_folium_calm_pin(CLASS_COLORS.get(vcls, "#356070")),
        ).add_to(mini)
        st_folium(mini, height=270, use_container_width=True, returned_objects=[], key="fp_real_mini_map")


# ---------------------------------------------------------------------------
# PAGE 3: Search & Best-Value Listings
# ---------------------------------------------------------------------------
def page_search_best_value(state: Dict[str, Any], use_osm: bool) -> None:
    st.subheader(":material/workspace_premium: Search & Best-Value Listings")
    st.caption(
        "Filter the 299 real Safranbolu listings by budget, area, and zoning. "
        "Results are ranked by lowest **Asking ÷ Predicted Ratio** (best value first)."
    )
    df = get_listings_df()
    max_p = float(df["fiyat_tl"].max())
    max_a = float(df["area_m2"].max())

    c1, c2, c3, c4 = st.columns([1.1, 1.1, 1.3, 0.8])
    with c1:
        b_min = st.number_input("Min Budget (TL)", min_value=0.0, max_value=max_p, value=0.0, step=250_000.0)
        b_max = st.number_input("Max Budget (TL)", min_value=100_000.0, max_value=max(max_p * 1.2, 50_000_000.0), value=min(5_000_000.0, max_p), step=250_000.0)
    with c2:
        a_min = st.number_input("Min Area (m²)", min_value=0.0, max_value=max_a, value=0.0, step=100.0)
        a_max = st.number_input("Max Area (m²)", min_value=100.0, max_value=max(max_a * 1.2, 100_000.0), value=min(10_000.0, max_a), step=250.0)
    with c3:
        imar_sel = st.multiselect("İmar Durumu", options=core.IMAR_CLASSES, default=core.IMAR_CLASSES, key="srch_imar")
    with c4:
        top_n = st.slider("Top Deals", 3, 25, 15)

    res = core.search(
        budget_max=b_max if b_max > 0 else None,
        budget_min=b_min if b_min > 0 else None,
        area_min=a_min if a_min > 0 else None,
        area_max=a_max if a_max > 0 else None,
        imar=imar_sel if imar_sel else None,
        top=top_n,
    )

    if res["count"] == 0:
        st.warning("No listings match your current filters.", icon=":material/info:")
        return

    top_df = pd.DataFrame(res["results"])
    top_df.insert(0, "rank", np.arange(1, len(top_df) + 1))

    k1, k2, k3 = st.columns(3)
    k1.metric("Matching Listings", f"{res['count']:,}")
    k2.metric("Best Deal Ratio (Ask ÷ Pred)", f"{top_df.iloc[0]['ratio']:.2f}x")
    k3.metric("Top Listing", f"{top_df.iloc[0]['ilan_no']} ({top_df.iloc[0]['mahalle_koy']})")

    m = build_base_leaflet_map(
        state=state,
        use_osm=use_osm,
        show_s2=True,
        show_index=True,
        show_value=False,
        center=(float(top_df["latitude"].mean()), float(top_df["longitude"].mean())),
        zoom=12,
        add_legend=True,
    )
    for row in top_df.itertuples():
        col = CLASS_COLORS.get(str(row.value_class), "#356070")
        folium.Marker(
            location=[float(row.latitude), float(row.longitude)],
            tooltip=f"#{row.rank} {row.ilan_no} ({row.mahalle_koy}) | {row.imar} | Ratio: {row.ratio:.2f}x",
            popup=folium.Popup(_listing_popup_html(row), max_width=310),
            icon=_folium_calm_pin(color=col, label=str(row.rank)),
        ).add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)
    st_folium(m, height=450, use_container_width=True, returned_objects=[], key="real_search_map")

    st.markdown(f"#### Top {len(top_df)} Best-Value Listings")
    cols = ["rank", "ilan_no", "mahalle_koy", "imar", "area_m2", "fiyat_tl", "unit_tl_m2", "pred_cv_tl_m2", "price_index", "ratio", "value_class"]
    st.dataframe(
        top_df[cols].rename(
            columns={
                "rank": "#",
                "ilan_no": "Listing",
                "mahalle_koy": "Mahalle / Köy",
                "imar": "İmar",
                "area_m2": "Area (m²)",
                "fiyat_tl": "Asking (TL)",
                "unit_tl_m2": "Ask (TL/m²)",
                "pred_cv_tl_m2": "Pred CV (TL/m²)",
                "price_index": "Price Index",
                "ratio": "Ask/Pred",
                "value_class": "Class",
            }
        ),
        width="stretch",
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# PAGE 4: What-If Scenarios (Facility + Parcel Rules)
# ---------------------------------------------------------------------------
def page_scenarios(state: Dict[str, Any], use_osm: bool) -> None:
    st.subheader(":material/tune: What-If Planning & Parcel Scenarios")

    tab_fac, tab_par = st.tabs(
        [
            ":material/add_location_alt: A. New Public Facility Scenario (30 m Spatial Impact)",
            ":material/edit_location_alt: B. Parcel Rule Change Scenario (İmar / Emsal / Gabari)",
        ]
    )

    with tab_fac:
        st.caption(
            "Place a new **Transit Station, Park, School, or Hospital** anywhere inside Safranbolu. "
            "Euclidean distances are recomputed locally on the 30 m grid and the predicted land value change (%) is mapped."
        )
        c1, c2, c3, c4 = st.columns([1.0, 1.0, 1.2, 0.9])
        with c1:
            sc_lat = st.number_input("Facility Latitude", value=41.25450, min_value=41.10, max_value=41.55, format="%.5f", step=0.005, key="sc_fac_lat")
        with c2:
            sc_lon = st.number_input("Facility Longitude", value=32.72500, min_value=32.55, max_value=33.00, format="%.5f", step=0.005, key="sc_fac_lon")
        with c3:
            kind_map = {
                "Metro / Transit Station": "transit",
                "Public Park": "park",
                "School": "school",
                "Hospital": "hospital",
            }
            kind_lbl = st.selectbox("Facility Type", list(kind_map.keys()))
            kind = kind_map[kind_lbl]
        with c4:
            rad_km = st.slider("Analysis Radius (km)", 1, 12, 5)

        if st.button("Run 30 m Facility Scenario", type="primary", icon=":material/play_arrow:", width="stretch"):
            with st.spinner("Recomputing 30 m distances and predicting LightGBM impact..."):
                try:
                    sc_res = core.scenario_facility(float(sc_lat), float(sc_lon), kind=kind, radius_km=float(rad_km))
                    # Encode scenario PNG into memory and immediately remove temporary PNG to keep repo clean
                    sc_uri, sc_path = get_overlay_uri(sc_res["overlay"]["url"], prefer_jpeg=False)
                    if sc_path.exists() and sc_path.name.startswith("scenario_"):
                        sc_path.unlink(missing_ok=True)
                    st.session_state["last_facility_scenario"] = {**sc_res, "overlay_uri": sc_uri, "kind_lbl": kind_lbl}
                except ValueError as exc:
                    st.error(str(exc), icon=":material/error:")

        sc_out = st.session_state.get("last_facility_scenario")
        if sc_out is not None:
            k1, k2, k3 = st.columns(3)
            k1.metric("Simulated Facility", sc_out["kind_lbl"])
            k2.metric("Max Local Value Increase", f"{sc_out['max_change_pct']:+.2f} %")
            k3.metric("Listings Affected (≥ 0.5%)", f"{sc_out['n_affected']:,}")

            m_col, t_col = st.columns([1.65, 1.0], gap="medium")
            with m_col:
                sm = build_base_leaflet_map(
                    state=state,
                    use_osm=use_osm,
                    show_s2=True,
                    show_index=False,
                    show_value=False,
                    center=(sc_out["lat"], sc_out["lon"]),
                    zoom=12,
                    add_legend=False,
                )
                if sc_out.get("overlay_uri"):
                    folium.raster_layers.ImageOverlay(
                        name=f"Scenario Change (±{sc_out['overlay']['lim']}%)",
                        image=sc_out["overlay_uri"],
                        bounds=sc_out["overlay"]["bounds"],
                        opacity=0.88,
                        zindex=10,
                    ).add_to(sm)
                folium.Marker(
                    location=[sc_out["lat"], sc_out["lon"]],
                    tooltip=f"Proposed New {sc_out['kind_lbl']}",
                    icon=_folium_calm_pin("#12324a"),
                ).add_to(sm)
                folium.LayerControl(collapsed=True).add_to(sm)
                st_folium(sm, height=420, use_container_width=True, returned_objects=[], key="facility_scenario_map")
                st.caption(f"Color scale: Red = value increase, Blue = value decrease (±{sc_out['overlay']['lim']}%).")

            with t_col:
                st.markdown("#### Distance-Ring Impact Summary")
                ring_rows = [
                    {
                        "Distance Ring": k.replace("within_", "≤ "),
                        "Before (TL/m²)": round(v["mean_before"], 1),
                        "After (TL/m²)": round(v["mean_after"], 1),
                        "Mean Change (%)": f"{v['mean_change_pct']:+.2f}%",
                    }
                    for k, v in sc_out["stats"].items()
                ]
                st.dataframe(pd.DataFrame(ring_rows), width="stretch", hide_index=True)

                if sc_out["affected_listings"]:
                    st.markdown("#### Most Affected Listings")
                    aff_df = pd.DataFrame(sc_out["affected_listings"][:12])[["ilan_no", "change_pct"]].rename(
                        columns={"ilan_no": "Listing", "change_pct": "Change (%)"}
                    )
                    st.dataframe(aff_df, width="stretch", hide_index=True)

    with tab_par:
        st.caption("Simulate changing a parcel's zoning (`imar`), Floor Area Ratio (`emsal`), height (`gabari_m`), or deed status at any Safranbolu coordinate.")
        df = get_listings_df()
        use_listing = st.checkbox("Start from an existing listing's location", value=True)
        if use_listing:
            l_opts = [f"{r.ilan_no} — {r.mahalle_koy} ({r.imar}, {r.area_m2:,.0f} m²)" for r in df.itertuples()]
            sel_l = st.selectbox("Baseline Listing", l_opts, key="sp_list_sel")
            row = df[df["ilan_no"].astype(str) == sel_l.split(" — ")[0]].iloc[0]
            def_lat, def_lon = float(row["latitude"]), float(row["longitude"])
            def_imar, def_area = str(row["imar"]), float(row["area_m2"])
        else:
            def_lat, def_lon, def_imar, def_area = 41.2508, 32.6930, "Arsa", 1000.0

        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("#### Baseline vs. Proposed Parcel Rules")
            p_lat = st.number_input("Latitude", value=def_lat, min_value=41.10, max_value=41.55, format="%.5f", key=f"sp_lat_{def_lat:.5f}")
            p_lon = st.number_input("Longitude", value=def_lon, min_value=32.55, max_value=33.00, format="%.5f", key=f"sp_lon_{def_lon:.5f}")
            p_area = st.number_input("Area (m²)", min_value=50.0, max_value=200000.0, value=def_area, step=50.0, key=f"sp_area_{def_area:.0f}")

            b_c1, b_c2 = st.columns(2)
            cur_imar = b_c1.selectbox("Current İmar", core.IMAR_CLASSES, index=core.IMAR_CLASSES.index(def_imar) if def_imar in core.IMAR_CLASSES else 0)
            new_imar = b_c2.selectbox("Proposed İmar", core.IMAR_CLASSES, index=core.IMAR_CLASSES.index("Konut") if "Konut" in core.IMAR_CLASSES else 0)

            e_c1, e_c2 = st.columns(2)
            cur_emsal = e_c1.number_input("Current Emsal", 0.0, 5.0, 0.0, step=0.05)
            new_emsal = e_c2.number_input("Proposed Emsal", 0.0, 5.0, 0.6, step=0.05)

            g_c1, g_c2 = st.columns(2)
            cur_gab = g_c1.number_input("Current Gabari (m)", 0.0, 50.0, 0.0, step=0.5)
            new_gab = g_c2.number_input("Proposed Gabari (m)", 0.0, 50.0, 9.5, step=0.5)

        with right:
            st.markdown("#### Predicted Valuation Impact")
            try:
                sp = core.scenario_parcel(
                    float(p_lat),
                    float(p_lon),
                    {"imar": cur_imar, "area_m2": float(p_area), "emsal": float(cur_emsal), "gabari_m": float(cur_gab), "hisseli": 0},
                    {"imar": new_imar, "emsal": float(new_emsal), "gabari_m": float(new_gab)},
                )
                bef, aft = sp["before"], sp["after"]
                r1, r2 = st.columns(2)
                r1.metric("Baseline TL/m²", fmt_tl_m2(bef["pred_tl_m2"]))
                r2.metric("Proposed TL/m²", fmt_tl_m2(aft["pred_tl_m2"]), delta=f"{sp['change_pct']:+.2f}%")

                r3, r4 = st.columns(2)
                r3.metric("Baseline Total", fmt_tl(bef["pred_total_tl"]))
                r4.metric("Proposed Total", fmt_tl(aft["pred_total_tl"]), delta=f"{aft['pred_total_tl'] - bef['pred_total_tl']:+,.0f} TL")

                cdf = pd.DataFrame(
                    [
                        {"Scenario": "Baseline", "TL/m²": bef["pred_tl_m2"], "Color": "#7c93a3"},
                        {"Scenario": "Proposed Rules", "TL/m²": aft["pred_tl_m2"], "Color": "#1a9850" if sp["change_pct"] >= 0 else "#d73027"},
                    ]
                )
                bar = (
                    alt.Chart(cdf)
                    .mark_bar(width=65, cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                    .encode(
                        x=alt.X("Scenario:N", title=""),
                        y=alt.Y("TL/m²:Q", title="Predicted Unit Value (TL/m²)"),
                        color=alt.Color("Color:N", scale=None, legend=None),
                        tooltip=["Scenario", alt.Tooltip("TL/m²:Q", format=",.0f")],
                    )
                    .properties(height=260)
                )
                st.altair_chart(bar, width="stretch")
            except ValueError as exc:
                st.error(str(exc), icon=":material/error:")


# ---------------------------------------------------------------------------
# PAGE 5: Upload New Data & Retrain Model
# ---------------------------------------------------------------------------
def page_upload_retrain(state: Dict[str, Any]) -> None:
    st.subheader(":material/upload_file: Upload New Data & Retrain Model")
    st.caption(
        "Upload validated Safranbolu parcel listings or new facility points (CSV / GeoJSON) and retrain "
        "Random Forest, XGBoost, and LightGBM with 5-fold 3 km spatial block cross-validation."
    )

    col_l, col_f = st.columns(2, gap="medium")

    with col_l:
        st.markdown("#### 1. Upload New Listings (Labels)")
        st.caption(
            f"Required: `latitude, longitude, area_m2, fiyat_tl, imar`. "
            f"Valid `imar`: `{', '.join(core.IMAR_CLASSES)}`. No seller names or phone numbers."
        )
        tmpl_l = pd.DataFrame(
            [{"latitude": 41.2500, "longitude": 32.7000, "area_m2": 1200, "fiyat_tl": 2400000,
              "imar": "Arsa", "emsal": 0.3, "gabari_m": 6.5, "hisseli": 0, "ilan_tarihi": "2026-12-20"}]
        )
        st.download_button(
            "Download Listing Template (CSV)",
            data=tmpl_l.to_csv(index=False).encode("utf-8-sig"),
            file_name="listing_template.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
        up_l = st.file_uploader("Upload Listings CSV or GeoJSON", type=["csv", "geojson", "json"], key="up_listings_file")
        if up_l is not None and st.button("Validate & Store Listings", icon=":material/check_circle:", width="stretch"):
            try:
                res = core.upload_listings(up_l.getvalue(), up_l.name)
                if res.get("ok"):
                    st.success(res["message"], icon=":material/check_circle:")
                else:
                    st.error("Upload rejected:", icon=":material/error:")
                    for e in res.get("errors", []):
                        st.markdown(f"- :material/close: {e}")
            except Exception as exc:
                st.error(f"Could not parse file: {exc}", icon=":material/error:")

    with col_f:
        st.markdown("#### 2. Upload New Facility Feature Points")
        st.caption(
            "Add new parks, transit stops, schools, or hospitals (`latitude, longitude, name` CSV or GeoJSON). "
            "The chosen distance band in `features.tif` is recomputed locally."
        )
        tmpl_f = pd.DataFrame([{"latitude": 41.2550, "longitude": 32.6900, "name": "New park"}])
        st.download_button(
            "Download Feature Template (CSV)",
            data=tmpl_f.to_csv(index=False).encode("utf-8-sig"),
            file_name="feature_template.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
        layer_opts = [k for k in core.UPLOAD_LAYER_FILES if k != "dist_main_road"]
        sel_layer = st.selectbox("Distance Layer to Update", layer_opts)
        up_f = st.file_uploader("Upload Feature Points CSV or GeoJSON", type=["csv", "geojson", "json"], key="up_features_file")
        if up_f is not None and st.button("Validate & Update Feature Layer", icon=":material/layers:", width="stretch"):
            try:
                res = core.upload_feature_layer(up_f.getvalue(), up_f.name, sel_layer)
                if res.get("ok"):
                    st.success(res["message"], icon=":material/check_circle:")
                else:
                    st.error("Upload rejected:", icon=":material/error:")
                    for e in res.get("errors", []):
                        st.markdown(f"- :material/close: {e}")
            except Exception as exc:
                st.error(f"Could not update layer: {exc}", icon=":material/error:")

    st.divider()
    st.markdown("#### 3. Retrain Spatial-CV Models & Regenerate 30 m Maps")
    meta = state["meta"]
    met = meta["metrics"]
    st.info(
        f"**Current Active Model:** `{meta['model']} {meta['version']}` ({meta['date']}) · "
        f"**n = {meta['n_train']}** · **R² (log) = {met['R2_log']:.3f}** · "
        f"**R² = {met['R2']:.3f}** · **RMSE = {met['RMSE_TL_m2']:,.0f} TL/m²**",
        icon=":material/model_training:",
    )

    if st.button("Retrain Model & Refresh 30 m Maps (~30–60 s)", type="primary", icon=":material/autorenew:", width="stretch"):
        with st.spinner("Running 5-fold 3 km spatial block CV across RF, XGBoost & LightGBM and regenerating 30 m maps..."):
            rt = core.retrain()
            encode_overlay_data_uri.clear()
            st.session_state["last_retrain_result"] = rt
        st.success(
            f"Model updated to **{rt['after']['model']} {rt['after']['version']}** ({rt['after']['date']}). "
            "30 m maps, Price Index, and listing predictions were regenerated.",
            icon=":material/check_circle:",
        )

    rt = st.session_state.get("last_retrain_result")
    if rt is not None:
        bef, aft = rt["before"], rt["after"]
        comp_tbl = pd.DataFrame(
            [
                {
                    "Stage": "Before",
                    "Version": bef["version"],
                    "Date": bef["date"],
                    "Best Model": bef["model"],
                    "n": bef["n_train"],
                    "R² (TL/m²)": round(bef["metrics"]["R2"], 4),
                    "R² (log)": round(bef["metrics"]["R2_log"], 4),
                    "RMSE (TL/m²)": round(bef["metrics"]["RMSE_TL_m2"], 1),
                },
                {
                    "Stage": "After",
                    "Version": aft["version"],
                    "Date": aft["date"],
                    "Best Model": aft["model"],
                    "n": aft["n_train"],
                    "R² (TL/m²)": round(aft["metrics"]["R2"], 4),
                    "R² (log)": round(aft["metrics"]["R2_log"], 4),
                    "RMSE (TL/m²)": round(aft["metrics"]["RMSE_TL_m2"], 1),
                },
            ]
        )
        st.dataframe(comp_tbl, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 6: Model & Spatial Analysis (CV Comparison, Moran's I, LISA, SHAP)
# ---------------------------------------------------------------------------
def page_model_analysis(state: Dict[str, Any]) -> None:
    st.subheader(":material/analytics: Model Comparison & Spatial Analysis")

    comp = pd.read_csv(MODELS / "model_comparison.csv")
    moran = json.load(open(CFG_ROOT / "docs" / "moran.json", encoding="utf-8"))
    shap_df = pd.read_csv(MODELS / "shap_importance.csv", index_col=0).rename_axis("Feature").reset_index()
    hist = core.history()

    st.markdown("#### Spatial Block Cross-Validation Comparison (3 km blocks, 5 folds)")
    st.dataframe(comp, width="stretch", hide_index=True)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown("#### Global Moran's I & LISA Spatial Clustering")
        st.write(
            f"**Global Moran's I** (`log10(TL/m²)`): **`{moran['moran_I']}`** "
            f"(expected `{moran['expected_I']}`, z = `{moran['z']}`, pseudo-p = `{moran['p_sim']}`, `{moran['weights']}`)"
        )
        lisa_parts = " · ".join(f"{k}: **{v}**" for k, v in moran["lisa_counts"].items())
        st.write(f"**LISA Clusters (p < 0.05):** {lisa_parts}")
        lisa_img = FIGS / "lisa_map.png"
        if lisa_img.exists():
            st.image(str(lisa_img), caption="LISA Spatial Autocorrelation Clusters", width="stretch")

    with c2:
        st.markdown("#### SHAP Feature Importance (Top 15)")
        shap_img = FIGS / "shap_summary.png"
        if shap_img.exists():
            st.image(str(shap_img), caption="SHAP Beeswarm Summary — Best LightGBM Model", width="stretch")
        st.dataframe(shap_df.head(15), width="stretch", hide_index=True)

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        cv_img = FIGS / "cv_scatter.png"
        if cv_img.exists():
            st.image(str(cv_img), caption="Observed vs. Predicted (Spatial Block CV)", width="stretch")
    with c4:
        val_img = FIGS / "value_map.png"
        if val_img.exists():
            st.image(str(val_img), caption="30 m Predicted Land Value Map (Safranbolu)", width="stretch")

    if hist:
        st.markdown("#### :material/history: Model Version History")
        hist_rows = [
            {
                "Version": h["version"],
                "Date": h["date"],
                "Model": h["model"],
                "n": h["n_train"],
                "R² (TL/m²)": round(h["metrics"]["R2"], 4),
                "R² (log)": round(h["metrics"]["R2_log"], 4),
                "RMSE (TL/m²)": round(h["metrics"]["RMSE_TL_m2"], 1),
                "Note": h.get("note", ""),
            }
            for h in hist
        ]
        st.dataframe(pd.DataFrame(hist_rows), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 7: Download Results & About
# ---------------------------------------------------------------------------
def page_downloads_and_about(state: Dict[str, Any]) -> None:
    st.subheader(":material/download: Download Valuation Results & System Methodology")
    df = get_listings_df()

    # Optional filtered CSV export
    f1, f2 = st.columns(2)
    imar_sel = f1.multiselect("Filter Export by İmar", options=core.IMAR_CLASSES, default=core.IMAR_CLASSES, key="dl_imar")
    cls_sel = f2.multiselect("Filter Export by Value Class", options=["underpriced", "fair", "overpriced"], default=["underpriced", "fair", "overpriced"], key="dl_cls")
    filt_df = df[df["imar"].isin(imar_sel) & df["value_class"].isin(cls_sel)].copy()

    st.metric("Filtered Listings Ready for CSV Export", f"{len(filt_df):,} / {len(df):,}")

    b1, b2, b3 = st.columns(3)
    with b1:
        st.download_button(
            "Filtered Predictions (CSV)",
            data=filt_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="safranbolu_listing_predictions_filtered.csv",
            mime="text/csv",
            type="primary",
            icon=":material/download:",
            width="stretch",
        )
    with b2:
        vp_path = PROCESSED / "value_points.geojson"
        if vp_path.exists():
            st.download_button(
                "Value Points (GeoJSON)",
                data=vp_path.read_bytes(),
                file_name="value_points.geojson",
                mime="application/geo+json",
                icon=":material/map:",
                width="stretch",
            )
    with b3:
        mc_path = MODELS / "model_comparison.csv"
        if mc_path.exists():
            st.download_button(
                "Model Comparison (CSV)",
                data=mc_path.read_bytes(),
                file_name="model_comparison.csv",
                mime="text/csv",
                icon=":material/table_chart:",
                width="stretch",
            )

    g1, g2, g3 = st.columns(3)
    with g1:
        pv_tif = PROCESSED / "predicted_value_30m.tif"
        if pv_tif.exists():
            st.download_button(
                "Predicted Value 30 m (GeoTIFF)",
                data=pv_tif.read_bytes(),
                file_name="predicted_value_30m.tif",
                mime="image/tiff",
                icon=":material/grid_on:",
                width="stretch",
            )
    with g2:
        pi_tif = PROCESSED / "price_index_30m.tif"
        if pi_tif.exists():
            st.download_button(
                "Price Index 30 m (GeoTIFF)",
                data=pi_tif.read_bytes(),
                file_name="price_index_30m.tif",
                mime="image/tiff",
                icon=":material/grid_on:",
                width="stretch",
            )
    with g3:
        mm_path = MODELS / "model_meta.json"
        if mm_path.exists():
            st.download_button(
                "Model Metadata (JSON)",
                data=mm_path.read_bytes(),
                file_name="model_meta.json",
                mime="application/json",
                icon=":material/data_object:",
                width="stretch",
            )

    st.divider()
    st.markdown("#### Preview of Listing Predictions Table")
    st.dataframe(filt_df, width="stretch", hide_index=True)

    with st.expander("Methodology, Features & Standalone Architecture", expanded=False, icon=":material/info:"):
        st.markdown(
            """
            - **Data:** 299 TKGM-verified *Satılık Arsa / Tarla* listings in Safranbolu (collected 10–17 Dec 2026; privacy-safe public attributes only).
            - **27 Features (Stored Locally):** Ad attributes (`imar`, `area_m2`, `emsal`, `gabari`, `hisseli`), Sentinel-2 L2A (22 Oct 2026: NDVI, NDBI, MNDWI), Copernicus GLO-30 DEM (elevation, slope), ESA WorldCover 2021 (built-up/tree/crop shares), GHSL 2000–2020 built-up change, and OpenStreetMap accessibility distances & road density.
            - **Reference Parcel Map:** 30 m predicted value and price index rasters represent a standardized reference parcel (1,000 m² Arsa, müstakil tapu, emsal 0) so every location in Safranbolu can be compared fairly.
            - **Standalone Compliance:** All inference, spatial interpolation, scenario recalculation, upload validation, and retraining run 100% locally with zero runtime calls to Google Earth Engine, Google Maps, or third-party APIs.
            """
        )


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    state = init_backend()
    page, use_osm = render_chrome(state)

    if page == NAV_OPTIONS[0]:
        page_valuation_map(state, use_osm)
    elif page == NAV_OPTIONS[1]:
        page_fair_price(state, use_osm)
    elif page == NAV_OPTIONS[2]:
        page_search_best_value(state, use_osm)
    elif page == NAV_OPTIONS[3]:
        page_scenarios(state, use_osm)
    elif page == NAV_OPTIONS[4]:
        page_upload_retrain(state)
    elif page == NAV_OPTIONS[5]:
        page_model_analysis(state)
    elif page == NAV_OPTIONS[6]:
        page_downloads_and_about(state)


if __name__ == "__main__":
    main()
