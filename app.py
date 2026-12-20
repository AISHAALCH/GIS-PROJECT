"""
A GIS and ML-Based Land Parcel Valuation System for Decision Support
Safranbolu, Karabük, Türkiye — CME434 Geographic Information Systems

Standalone Web GIS application using Python, Streamlit, and Folium/Leaflet.
All ML inference, spatial interpolation, validation, and retraining run 100% locally.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import utils

# ---------------------------------------------------------------------------
# Page Configuration & Styling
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
        padding-top: 1.1rem;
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
        background: linear-gradient(135deg, #1b3644 0%, #2b5063 60%, #3d6d7d 100%);
        color: #f8fafc;
        padding: 1rem 1.35rem;
        border-radius: 12px;
        margin-bottom: 0.75rem;
        box-shadow: 0 4px 14px rgba(27, 54, 68, 0.14);
    }
    .header-title {
        font-size: 1.32rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.3;
    }
    .header-subtitle {
        font-size: 0.88rem;
        opacity: 0.9;
        margin-top: 0.25rem;
    }
    .mode-pill-demo {
        display: inline-block;
        background: #f3efe6;
        color: #6b532e;
        border: 1px solid #d6c5a3;
        padding: 0.18rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }
    .mode-pill-real {
        display: inline-block;
        background: #e6f1ee;
        color: #27594f;
        border: 1px solid #9cc2b8;
        padding: 0.18rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }
    .verdict-under {
        background: #f1f7f5;
        border: 1.5px solid #5e9688;
        border-left: 5px solid #3c7568;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        color: #234d44;
    }
    .verdict-fair {
        background: #f2f6f9;
        border: 1.5px solid #6e92ad;
        border-left: 5px solid #356070;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        color: #1f3c4d;
    }
    .verdict-over {
        background: #faf3f3;
        border: 1.5px solid #bd8888;
        border-left: 5px solid #965757;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        color: #633535;
    }
    .info-card {
        background: #f8fafb;
        border: 1px solid #dce5ec;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.65rem;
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
# Color & Formatting Helpers (Calm Unified Slate-Teal Cartographic Palette)
# ---------------------------------------------------------------------------
VALUE_CLASS_COLORS: Dict[str, str] = {
    "Very Low (<70)": "#b8cdd9",
    "Low (70–90)": "#86adc2",
    "Medium (90–115)": "#55849c",
    "High (115–145)": "#345e75",
    "Very High (>145)": "#1d3c4f",
}

VALUE_CLASS_ORDER: List[str] = list(VALUE_CLASS_COLORS.keys())

NAV_OPTIONS: List[str] = [
    ":material/map: Valuation Map & Price Index",
    ":material/balance: Fair-Price Check (Buyers)",
    ":material/workspace_premium: Search & Best-Value Listings",
    ":material/tune: What-If Scenario Simulation",
    ":material/upload_file: Upload Data & Retrain Model",
    ":material/download: Download Valuation Results",
]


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


def _inline_svg_badge(color: str = "#356070", size: int = 18) -> str:
    return (
        f'<svg class="inline-svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        f'<circle cx="12" cy="12" r="9"/><polyline points="9 12 11 14 15 10"/></svg>'
    )


def _folium_calm_pin(color: str = "#356070", label: str = "") -> folium.DivIcon:
    """Create a calm, unified minimalist SVG map pin or numbered badge for Folium."""
    if label:
        html = (
            f'<div style="width:26px;height:26px;border-radius:50%;'
            f'background:{color};border:2px solid #ffffff;'
            f'box-shadow:0 2px 6px rgba(15,23,42,0.28);'
            f'color:#ffffff;font-family:Segoe UI,Arial,sans-serif;'
            f'font-size:11px;font-weight:700;display:flex;'
            f'align-items:center;justify-content:center;">{label}</div>'
        )
        return folium.DivIcon(html=html, icon_size=(26, 26), icon_anchor=(13, 13))

    svg = (
        f'<svg width="26" height="34" viewBox="0 0 26 34" xmlns="http://www.w3.org/2000/svg" '
        f'style="filter:drop-shadow(0 2px 4px rgba(15,23,42,0.28));">'
        f'<path d="M13 1C6.9 1 2 5.9 2 12c0 8.2 11 20 11 20s11-11.8 11-20C24 5.9 19.1 1 13 1z" '
        f'fill="{color}" stroke="#ffffff" stroke-width="2"/>'
        f'<circle cx="13" cy="12" r="4.2" fill="#ffffff"/>'
        f'</svg>'
    )
    return folium.DivIcon(html=svg, icon_size=(26, 34), icon_anchor=(13, 32))


def index_to_color(price_index: float) -> str:
    """Map a Land Price Index value (median = 100) to a calm sequential slate-teal palette."""
    if price_index < 70.0:
        return "#b8cdd9"
    if price_index < 90.0:
        return "#86adc2"
    if price_index < 115.0:
        return "#55849c"
    if price_index < 145.0:
        return "#345e75"
    return "#1d3c4f"


def fmt_tl(val: float) -> str:
    return f"{val:,.0f} TL"


def fmt_tl_m2(val: float) -> str:
    return f"{val:,.0f} TL/m²"


# ---------------------------------------------------------------------------
# Session State Initialization (Cached Initial Load)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Initializing Safranbolu GIS & ML Valuation Engine...")
def _bootstrap_initial_state() -> Dict[str, Any]:
    return utils.load_initial_system()


def get_system_state() -> Dict[str, Any]:
    """Return mutable session state seeded once from the plug-and-play loader."""
    if "dss_state" not in st.session_state:
        base = _bootstrap_initial_state()
        st.session_state["dss_state"] = {
            **base,
            "df": base["df"].copy(),
            "metrics": dict(base["metrics"]),
            "retrain_history": list(base["retrain_history"]),
        }
    return st.session_state["dss_state"]


# ---------------------------------------------------------------------------
# Persistent Branding, Mode Indicator & Disclaimer (Every Page)
# ---------------------------------------------------------------------------
def render_persistent_chrome(state: Dict[str, Any]) -> Tuple[str, bool]:
    """Render sidebar navigation, map settings, model status, and top mode banner."""
    with st.sidebar:
        st.divider()
        st.markdown("### :material/explore: Navigation")
        page = st.radio(
            "Select Module",
            options=NAV_OPTIONS,
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("### :material/layers: Standalone Map Settings")
        use_osm = st.toggle(
            "Optional Online Basemap (OpenStreetMap)",
            value=False,
            help=(
                "OFF = 100% offline vector mode using local Safranbolu boundary, "
                "road corridors, graticule, valuation grid, and mahalle polygons. "
                "ON = adds OpenStreetMap tiles as an optional background layer."
            ),
        )
        if not use_osm:
            st.caption("Running in **Offline Local Vector Mode** (zero external requests).")
        else:
            st.caption("Optional OpenStreetMap background tiles enabled.")

        st.divider()
        metrics = state["metrics"]
        st.markdown("### :material/analytics: Active Model Status")
        st.caption(
            f"**Mode:** {state['mode_label']}  \n"
            f"**Source:** `{state['data_source']}`  \n"
            f"**Version:** `{metrics.get('model_version', 'v1.0')}`  \n"
            f"**Updated:** {metrics.get('trained_at', '—')}  \n"
            f"**Parcels:** {len(state['df']):,}  \n"
            f"**R²:** `{metrics.get('r2', 0.0):.3f}` | **RMSE:** `{metrics.get('rmse', 0.0):,.0f} TL/m²`"
        )

    # Top Persistent Header Banner + Mode Badge
    is_real = state["mode"] in ("real", "real_partial")
    pill_html = (
        f'<span class="mode-pill-real">● {state["mode_label"].upper()}</span>'
        if is_real
        else '<span class="mode-pill-demo">● DEMO MODE — SYNTHETIC SAFRANBOLU DATA</span>'
    )
    mode_hint = (
        f"Loaded from local files ({state['data_source']})."
        if is_real
        else "Real files not found in data/ or model/. Using 300 synthetic Safranbolu parcels & local Random Forest model — drop real files into data/ and model/ to auto-switch."
    )

    st.markdown(
        f"""
        <div class="header-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div class="header-title">A GIS and ML-Based Land Parcel Valuation System for Decision Support</div>
                <div>{pill_html}</div>
            </div>
            <div class="header-subtitle">
                Safranbolu, Karabük, Türkiye &nbsp;|&nbsp; CME434 Geographic Information Systems, Karabük University &nbsp;|&nbsp; Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab
            </div>
            <div style="font-size:0.78rem; opacity:0.84; margin-top:4px;">{mode_hint}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    return page, use_osm


# ---------------------------------------------------------------------------
# Offline-Capable Folium Map Builder
# ---------------------------------------------------------------------------
def _add_offline_base_layers(m: folium.Map, use_osm: bool) -> None:
    """Add crisp offline vector canvas styling, graticule, study-area boundary, and local roads."""
    if not use_osm:
        m.get_root().header.add_child(
            folium.Element(
                "<style>.leaflet-container { background: #edf2f7 !important; }</style>"
            )
        )

    # Local coordinate graticule (light reference grid)
    graticule_group = folium.FeatureGroup(
        name="Local Coordinate Graticule", show=not use_osm
    )
    for lat in np.arange(41.20, 41.31, 0.02):
        folium.PolyLine(
            locations=[[float(lat), 32.60], [float(lat), 32.84]],
            color="#cbd5e1",
            weight=0.8,
            dash_array="4,4",
            opacity=0.75,
        ).add_to(graticule_group)
    for lon in np.arange(32.62, 32.84, 0.03):
        folium.PolyLine(
            locations=[[41.19, float(lon)], [41.31, float(lon)]],
            color="#cbd5e1",
            weight=0.8,
            dash_array="4,4",
            opacity=0.75,
        ).add_to(graticule_group)
    graticule_group.add_to(m)

    # Study-area boundary polygon
    boundary_gj = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [utils.SAFRANBOLU_STUDY_BOUNDARY],
                },
                "properties": {"name": "Safranbolu Study Area"},
            }
        ],
    }
    folium.GeoJson(
        boundary_gj,
        name="Safranbolu Study Area Boundary",
        style_function=lambda _: {
            "fillColor": "#ffffff" if not use_osm else "transparent",
            "fillOpacity": 0.45 if not use_osm else 0.0,
            "color": "#1e3a5f",
            "weight": 2.0,
            "dashArray": "6,4",
        },
        tooltip="Safranbolu Study Area (Karabük, Türkiye)",
    ).add_to(m)

    # Local reference road corridors (offline orientation)
    roads_group = folium.FeatureGroup(name="Local Road Corridors", show=True)
    for road in utils.LOCAL_MAIN_ROADS:
        latlon = [[c[1], c[0]] for c in road["coords"]]
        folium.PolyLine(
            locations=latlon,
            color="#64748b",
            weight=2.2,
            opacity=0.75,
            tooltip=road["name"],
        ).add_to(roads_group)
    roads_group.add_to(m)


def _add_price_index_legend(m: folium.Map, median_tl_m2: float) -> None:
    """Attach a clean floating cartographic legend to the Folium map."""
    legend_html = f"""
    <div style="
        position: fixed;
        bottom: 24px;
        left: 18px;
        z-index: 9999;
        background: rgba(255, 255, 255, 0.94);
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 10px 12px;
        font-family: 'Segoe UI', Arial, sans-serif;
        font-size: 12px;
        color: #0f172a;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.14);
        min-width: 195px;
    ">
        <div style="font-weight:700; margin-bottom:4px; color:#0f2942;">
            Land Price Index (Median = 100)
        </div>
        <div style="font-size:11px; color:#475569; margin-bottom:6px;">
            Study-Area Median: <strong>{median_tl_m2:,.0f} TL/m²</strong>
        </div>
        <div><span style="display:inline-block;width:12px;height:12px;background:#1d3c4f;border-radius:3px;margin-right:6px;"></span>Very High (&gt; 145)</div>
        <div><span style="display:inline-block;width:12px;height:12px;background:#345e75;border-radius:3px;margin-right:6px;"></span>High (115 – 145)</div>
        <div><span style="display:inline-block;width:12px;height:12px;background:#55849c;border-radius:3px;margin-right:6px;"></span>Medium (90 – 115)</div>
        <div><span style="display:inline-block;width:12px;height:12px;background:#86adc2;border-radius:3px;margin-right:6px;"></span>Low (70 – 90)</div>
        <div><span style="display:inline-block;width:12px;height:12px;background:#b8cdd9;border-radius:3px;margin-right:6px;"></span>Very Low (&lt; 70)</div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))


def create_valuation_map(
    df_filtered: pd.DataFrame,
    df_all: pd.DataFrame,
    median_pred_tl_m2: float,
    use_osm: bool,
    overlay_mode: str,
    selected_parcel_id: Optional[str] = None,
    clicked_coord: Optional[Tuple[float, float]] = None,
) -> folium.Map:
    """Construct the main Safranbolu Valuation & Price Index Leaflet/Folium map."""
    center_lat = (
        float(df_filtered["latitude"].mean())
        if not df_filtered.empty
        else utils.SAFRANBOLU_CENTER[0]
    )
    center_lon = (
        float(df_filtered["longitude"].mean())
        if not df_filtered.empty
        else utils.SAFRANBOLU_CENTER[1]
    )

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=13,
        tiles="OpenStreetMap" if use_osm else None,
        control_scale=True,
    )
    _add_offline_base_layers(m, use_osm)

    # Regular Grid Heatmap Layer
    if overlay_mode in ("Regular Grid Heatmap", "Both") and not df_filtered.empty:
        grid_gj = utils.build_valuation_grid_geojson(df_filtered, median_pred_tl_m2)
        folium.GeoJson(
            grid_gj,
            name="Regular Valuation Grid (TL/m² & Price Index)",
            style_function=lambda feat: {
                "fillColor": index_to_color(feat["properties"]["price_index"]),
                "color": "#ffffff",
                "weight": 0.7,
                "fillOpacity": 0.56,
            },
            highlight_function=lambda _: {
                "weight": 2.2,
                "color": "#0f2942",
                "fillOpacity": 0.78,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=[
                    "cell_id",
                    "mahalle_near",
                    "pred_tl_m2",
                    "price_index",
                    "value_class",
                    "parcel_count",
                ],
                aliases=[
                    "Grid Cell:",
                    "Nearest Mahalle:",
                    "Predicted TL/m²:",
                    "Price Index:",
                    "Value Class:",
                    "Parcels in Cell:",
                ],
                localize=True,
            ),
        ).add_to(m)

    # Mahalle Aggregated Zones Layer
    if overlay_mode in ("Mahalle Valuation Zones", "Both") and not df_filtered.empty:
        _, mah_gj = utils.build_mahalle_summary_and_geojson(
            df_filtered, median_pred_tl_m2
        )
        folium.GeoJson(
            mah_gj,
            name="Mahalle Valuation Zones",
            style_function=lambda feat: {
                "fillColor": index_to_color(feat["properties"]["price_index"]),
                "color": "#1e293b",
                "weight": 1.6,
                "fillOpacity": 0.44 if overlay_mode == "Mahalle Valuation Zones" else 0.25,
            },
            highlight_function=lambda _: {
                "weight": 2.6,
                "color": "#0f2942",
                "fillOpacity": 0.68,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=[
                    "mahalle",
                    "parcel_count",
                    "median_pred_tl_m2",
                    "price_index",
                    "value_class",
                ],
                aliases=[
                    "Mahalle:",
                    "Listings:",
                    "Median Pred. TL/m²:",
                    "Price Index:",
                    "Class:",
                ],
                localize=True,
            ),
        ).add_to(m)

    # Mahalle reference labels (especially crisp in offline mode)
    labels_group = folium.FeatureGroup(name="Mahalle Labels", show=True)
    for m_info in utils.SAFRANBOLU_MAHALLES:
        folium.Marker(
            location=[m_info["lat"], m_info["lon"]],
            icon=folium.DivIcon(
                html=(
                    f'<div style="font-size:10px;font-weight:700;color:#0f2942;'
                    f'text-shadow:1px 1px 2px #ffffff,-1px -1px 2px #ffffff;'
                    f'white-space:nowrap;pointer-events:none;">{m_info["name"]}</div>'
                )
            ),
        ).add_to(labels_group)
    labels_group.add_to(m)

    # Parcel Points Layer
    points_group = folium.FeatureGroup(name="Land Parcel Listings", show=True)
    for row in df_filtered.itertuples():
        is_selected = selected_parcel_id is not None and row.parcel_id == selected_parcel_id
        color = index_to_color(float(row.price_index))
        popup_html = (
            f"<div style='font-family:Segoe UI,Arial,sans-serif;font-size:12px;min-width:210px;'>"
            f"<strong style='color:#0f2942;'>{row.parcel_id} — {row.mahalle}</strong><br/>"
            f"<b>Zoning:</b> {row.imar_durumu} | <b>Area:</b> {row.m2:,.0f} m²<br/>"
            f"<b>Emsal:</b> {row.kaks_emsal:.2f} | <b>Gabari:</b> {row.gabari:.1f} m<br/>"
            f"<b>Asking:</b> {row.tl_m2:,.0f} TL/m² ({row.fiyat_tl:,.0f} TL)<br/>"
            f"<b>Predicted:</b> {row.pred_tl_m2:,.0f} TL/m² ({row.pred_total_tl:,.0f} TL)<br/>"
            f"<b>Price Index:</b> {row.price_index:.1f} ({row.value_class})<br/>"
            f"<b>Fair-Price Check:</b> <b>{row.fair_price_status}</b> ({row.price_diff_pct:+.1f}%)"
            f"</div>"
        )
        folium.CircleMarker(
            location=[float(row.latitude), float(row.longitude)],
            radius=9 if is_selected else 5.5,
            color="#1b3644" if is_selected else "#334e5c",
            weight=2.8 if is_selected else 1.0,
            fill=True,
            fill_color="#c49a6c" if is_selected else color,
            fill_opacity=0.95 if is_selected else 0.88,
            tooltip=(
                f"{row.parcel_id} | {row.mahalle} ({row.imar_durumu}) | "
                f"Pred: {row.pred_tl_m2:,.0f} TL/m² | Index: {row.price_index:.1f}"
            ),
            popup=folium.Popup(popup_html, max_width=290),
        ).add_to(points_group)
    points_group.add_to(m)

    # Clicked coordinate marker
    if clicked_coord is not None:
        folium.Marker(
            location=[clicked_coord[0], clicked_coord[1]],
            tooltip=f"Inspected Point ({clicked_coord[0]:.5f}, {clicked_coord[1]:.5f})",
            icon=_folium_calm_pin(color="#356070"),
        ).add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)
    _add_price_index_legend(m, median_pred_tl_m2)
    return m


# ---------------------------------------------------------------------------
# PAGE 1: Interactive Valuation Map & Price Index
# ---------------------------------------------------------------------------
def page_valuation_map(state: Dict[str, Any], use_osm: bool) -> None:
    st.subheader(":material/map: Interactive Valuation Map & Land Price Index")
    df = state["df"]
    median_tl_m2 = state["median_pred_tl_m2"]

    # Filter bar
    f1, f2, f3, f4 = st.columns([1.3, 1.4, 1.3, 1.2])
    with f1:
        imar_sel = st.multiselect(
            "Zoning (imar_durumu)",
            options=utils.ALLOWED_IMAR,
            default=utils.ALLOWED_IMAR,
        )
    with f2:
        vclass_sel = st.multiselect(
            "Value Class (Price Index)",
            options=VALUE_CLASS_ORDER,
            default=VALUE_CLASS_ORDER,
        )
    with f3:
        mah_options = sorted(df["mahalle"].unique().tolist())
        mah_sel = st.multiselect(
            "Mahalle (Optional Filter)",
            options=mah_options,
            default=[],
            placeholder="All Safranbolu Mahalles",
        )
    with f4:
        overlay_mode = st.selectbox(
            "Heatmap Overlay Layer",
            options=["Regular Grid Heatmap", "Mahalle Valuation Zones", "Both"],
            index=0,
        )

    filtered = df[
        df["imar_durumu"].isin(imar_sel) & df["value_class"].isin(vclass_sel)
    ].copy()
    if mah_sel:
        filtered = filtered[filtered["mahalle"].isin(mah_sel)]

    # Summary KPIs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Displayed Parcels", f"{len(filtered):,} / {len(df):,}")
    k2.metric(
        "Study-Area Median (Index = 100)",
        fmt_tl_m2(median_tl_m2),
    )
    k3.metric(
        "Filtered Avg Predicted",
        fmt_tl_m2(float(filtered["pred_tl_m2"].mean())) if not filtered.empty else "—",
    )
    k4.metric(
        "Filtered Avg Price Index",
        f"{filtered['price_index'].mean():.1f}" if not filtered.empty else "—",
    )

    if filtered.empty:
        st.warning("No parcels match the selected filters. Adjust your filters above.")
        return

    map_col, inspect_col = st.columns([2.25, 1.05], gap="medium")

    with inspect_col:
        st.markdown("#### :material/search: Point & Parcel Inspector")
        parcel_choices = ["(Click map or select parcel...)"] + [
            f"{r.parcel_id} — {r.mahalle} ({r.imar_durumu}, {r.m2:,.0f} m²)"
            for r in filtered.itertuples()
        ]
        chosen_label = st.selectbox("Select Listing to Inspect", parcel_choices)
        selected_pid = (
            chosen_label.split(" — ")[0]
            if chosen_label != parcel_choices[0]
            else None
        )

        # Custom click-prediction assumptions when user clicks open space on the map
        with st.expander("Assumptions for Clicked Map Point", expanded=False):
            click_imar = st.selectbox("Assumed Zoning", utils.ALLOWED_IMAR, index=0)
            click_m2 = st.number_input("Assumed Area (m²)", 100, 20000, 600, step=50)
            click_kaks = st.slider("Assumed KAKS / Emsal", 0.05, 3.0, 1.2, step=0.05)
            click_gabari = st.slider("Assumed Gabari (m)", 0.0, 24.5, 12.5, step=0.5)

    clicked_coord: Optional[Tuple[float, float]] = st.session_state.get(
        "map_last_clicked_coord"
    )

    with map_col:
        fmap = create_valuation_map(
            df_filtered=filtered,
            df_all=df,
            median_pred_tl_m2=median_tl_m2,
            use_osm=use_osm,
            overlay_mode=overlay_mode,
            selected_parcel_id=selected_pid,
            clicked_coord=clicked_coord,
        )
        map_out = st_folium(
            fmap,
            height=540,
            use_container_width=True,
            returned_objects=["last_clicked", "last_object_clicked"],
            key="main_valuation_map",
        )

    # Interpret click events
    clicked_obj = map_out.get("last_object_clicked") if map_out else None
    clicked_pt = map_out.get("last_clicked") if map_out else None

    matched_parcel: Optional[pd.Series] = None
    if selected_pid is not None:
        sub = filtered[filtered["parcel_id"] == selected_pid]
        if not sub.empty:
            matched_parcel = sub.iloc[0]
    elif clicked_obj and clicked_obj.get("lat") is not None:
        # Match nearest listing within 65 meters of clicked marker
        clat, clon = float(clicked_obj["lat"]), float(clicked_obj["lng"])
        dists = filtered.apply(
            lambda r: utils.haversine_m(clat, clon, float(r["latitude"]), float(r["longitude"])),
            axis=1,
        )
        if not dists.empty and float(dists.min()) <= 65.0:
            matched_parcel = filtered.loc[dists.idxmin()]

    with inspect_col:
        if matched_parcel is not None:
            st.markdown(
                f"""
                <div class="info-card">
                    <div style="font-weight:700;font-size:1.02rem;color:#1b3644;">
                        {_inline_svg_pin('#356070', 16)}{matched_parcel['parcel_id']} — {matched_parcel['mahalle']}
                    </div>
                    <div style="font-size:0.84rem;color:#475569;margin-bottom:8px;">
                        {matched_parcel['imar_durumu']} | {matched_parcel['tapu_durumu']} | {matched_parcel['m2']:,.0f} m²
                    </div>
                    <div><strong>Predicted Value:</strong> {fmt_tl_m2(float(matched_parcel['pred_tl_m2']))}</div>
                    <div><strong>Predicted Total:</strong> {fmt_tl(float(matched_parcel['pred_total_tl']))}</div>
                    <div><strong>Land Price Index:</strong> <b>{matched_parcel['price_index']:.1f}</b> ({matched_parcel['value_class']})</div>
                    <hr style="margin:8px 0;"/>
                    <div><strong>Asking Price:</strong> {fmt_tl_m2(float(matched_parcel['tl_m2']))} ({fmt_tl(float(matched_parcel['fiyat_tl']))})</div>
                    <div><strong>Fair-Price Verdict:</strong> <b>{matched_parcel['fair_price_status']}</b> ({matched_parcel['price_diff_pct']:+.1f}%)</div>
                    <hr style="margin:8px 0;"/>
                    <div style="font-size:0.82rem;color:#334155;">
                        <strong>Emsal:</strong> {matched_parcel['kaks_emsal']:.2f} &nbsp;|&nbsp;
                        <strong>Gabari:</strong> {matched_parcel['gabari']:.1f} m<br/>
                        <strong>NDVI:</strong> {matched_parcel['ndvi']:.2f} &nbsp;|&nbsp;
                        <strong>NDBI:</strong> {matched_parcel['ndbi']:.2f} &nbsp;|&nbsp;
                        <strong>VIIRS:</strong> {matched_parcel['viirs_ntl']:.1f}<br/>
                        <strong>Elev:</strong> {matched_parcel['elevation_m']:.0f} m &nbsp;|&nbsp;
                        <strong>Slope:</strong> {matched_parcel['slope_deg']:.1f}°<br/>
                        <strong>Dist Center:</strong> {matched_parcel['dist_center_m']:,.0f} m &nbsp;|&nbsp;
                        <strong>Park:</strong> {matched_parcel['dist_park_m']:,.0f} m<br/>
                        <strong>Bus Stop:</strong> {matched_parcel['dist_bus_stop_m']:,.0f} m &nbsp;|&nbsp;
                        <strong>Main Road:</strong> {matched_parcel['dist_main_road_m']:,.0f} m
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif clicked_pt and clicked_pt.get("lat") is not None:
            clat, clon = float(clicked_pt["lat"]), float(clicked_pt["lng"])
            st.session_state["map_last_clicked_coord"] = (clat, clon)
            in_bounds = (
                utils.SAFRANBOLU_BOUNDS["lat_min"] <= clat <= utils.SAFRANBOLU_BOUNDS["lat_max"]
                and utils.SAFRANBOLU_BOUNDS["lon_min"] <= clon <= utils.SAFRANBOLU_BOUNDS["lon_max"]
            )
            if not in_bounds:
                st.warning(
                    f"Clicked location ({clat:.4f}, {clon:.4f}) is outside Safranbolu bounds."
                )
            else:
                pred_res = utils.predict_single_location(
                    model=state["model"],
                    reference_df=df,
                    median_pred_tl_m2=median_tl_m2,
                    latitude=clat,
                    longitude=clon,
                    m2=float(click_m2),
                    imar_durumu=click_imar,
                    kaks_emsal=float(click_kaks),
                    gabari=float(click_gabari),
                )
                feat = pred_res["features"]
                st.markdown(
                    f"""
                    <div class="info-card">
                        <div style="font-weight:700;font-size:1.0rem;color:#1b3644;">
                            {_inline_svg_target('#356070', 16)}Clicked Location Valuation
                        </div>
                        <div style="font-size:0.82rem;color:#475569;margin-bottom:8px;">
                            Lat {clat:.5f}, Lon {clon:.5f} • Nearest: <b>{feat['mahalle']}</b>
                        </div>
                        <div><strong>Predicted Unit Value:</strong> {fmt_tl_m2(pred_res['pred_tl_m2'])}</div>
                        <div><strong>Predicted Total ({click_m2:,} m²):</strong> {fmt_tl(pred_res['pred_total_tl'])}</div>
                        <div><strong>Land Price Index:</strong> <b>{pred_res['price_index']:.1f}</b> ({pred_res['value_class']})</div>
                        <hr style="margin:8px 0;"/>
                        <div style="font-size:0.81rem;color:#334155;">
                            <strong>Zoning:</strong> {click_imar} | <strong>Emsal:</strong> {click_kaks:.2f} | <strong>Gabari:</strong> {click_gabari:.1f} m<br/>
                            <strong>Dist Center:</strong> {feat['dist_center_m']:,.0f} m | <strong>Bus:</strong> {feat['dist_bus_stop_m']:,.0f} m<br/>
                            <strong>Dist Park:</strong> {feat['dist_park_m']:,.0f} m | <strong>Elev:</strong> {feat['elevation_m']:.0f} m
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info(
                "Click **any point** on the map for instant local ML valuation, "
                "click a **parcel circle marker**, or select a listing from the dropdown above."
            )

    # Mahalle Price Index Summary Table
    with st.expander("Mahalle Valuation & Price Index Breakdown", expanded=False, icon=":material/table_chart:"):
        mah_summary, _ = utils.build_mahalle_summary_and_geojson(
            filtered, median_tl_m2
        )
        st.dataframe(
            mah_summary.rename(
                columns={
                    "mahalle": "Mahalle",
                    "parcel_count": "Listings",
                    "median_ask_tl_m2": "Median Ask (TL/m²)",
                    "median_pred_tl_m2": "Median Pred (TL/m²)",
                    "price_index": "Price Index",
                    "value_class": "Value Class",
                    "avg_m2": "Avg Area (m²)",
                }
            ),
            width="stretch",
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# PAGE 2: Fair-Price Check (For Buyers)
# ---------------------------------------------------------------------------
def page_fair_price_check(state: Dict[str, Any], use_osm: bool) -> None:
    st.subheader(":material/balance: Fair-Price Check (For Buyers)")
    st.caption(
        "Compare a parcel's asking price against the locally trained ML valuation. "
        "Parcels within **±15%** of predicted value are classified as **Fair**; "
        "below −15% as **Underpriced**; above +15% as **Overpriced**."
    )

    df = state["df"]
    median_tl_m2 = state["median_pred_tl_m2"]

    input_mode = st.radio(
        "Evaluation Mode",
        options=["Select Existing Listing", "Enter Custom Parcel Parameters"],
        horizontal=True,
    )

    eval_result: Optional[Dict[str, Any]] = None

    if input_mode == "Select Existing Listing":
        listing_labels = [
            f"{r.parcel_id} | {r.mahalle} | {r.imar_durumu} | {r.m2:,.0f} m² | Ask: {r.fiyat_tl:,.0f} TL"
            for r in df.itertuples()
        ]
        chosen = st.selectbox("Choose a Safranbolu Parcel Listing", listing_labels)
        pid = chosen.split(" | ")[0]
        row = df[df["parcel_id"] == pid].iloc[0]

        asking_total = float(row["fiyat_tl"])
        asking_unit = float(row["tl_m2"])
        pred_unit = float(row["pred_tl_m2"])
        pred_total = float(row["pred_total_tl"])
        diff_pct = float(row["price_diff_pct"])
        status = str(row["fair_price_status"])

        eval_result = {
            "title": f"{row['parcel_id']} — {row['mahalle']} ({row['imar_durumu']})",
            "lat": float(row["latitude"]),
            "lon": float(row["longitude"]),
            "m2": float(row["m2"]),
            "imar": str(row["imar_durumu"]),
            "kaks": float(row["kaks_emsal"]),
            "gabari": float(row["gabari"]),
            "tapu": str(row["tapu_durumu"]),
            "asking_unit": asking_unit,
            "asking_total": asking_total,
            "pred_unit": pred_unit,
            "pred_total": pred_total,
            "price_index": float(row["price_index"]),
            "diff_pct": diff_pct,
            "status": status,
        }
    else:
        c1, c2 = st.columns(2)
        with c1:
            mah_names = [m["name"] for m in utils.SAFRANBOLU_MAHALLES]
            sel_mah = st.selectbox("Mahalle (Sets Default Center Coordinates)", mah_names)
            m_ref = next(m for m in utils.SAFRANBOLU_MAHALLES if m["name"] == sel_mah)
            lat = st.number_input(
                "Latitude (Safranbolu: 41.15–41.45)",
                min_value=utils.SAFRANBOLU_BOUNDS["lat_min"],
                max_value=utils.SAFRANBOLU_BOUNDS["lat_max"],
                value=float(m_ref["lat"]),
                format="%.6f",
                step=0.001,
                key=f"fp_lat_{sel_mah}",
            )
            lon = st.number_input(
                "Longitude (Safranbolu: 32.50–32.95)",
                min_value=utils.SAFRANBOLU_BOUNDS["lon_min"],
                max_value=utils.SAFRANBOLU_BOUNDS["lon_max"],
                value=float(m_ref["lon"]),
                format="%.6f",
                step=0.001,
                key=f"fp_lon_{sel_mah}",
            )
            imar = st.selectbox("Zoning (imar_durumu)", utils.ALLOWED_IMAR, index=0)
            tapu = st.selectbox("Title Deed (tapu_durumu)", utils.ALLOWED_TAPU, index=0)

        with c2:
            m2 = st.number_input("Parcel Area (m²)", min_value=50.0, max_value=100000.0, value=600.0, step=25.0)
            kaks = st.slider("FAR / Emsal (kaks_emsal)", 0.05, 3.0, 1.2, step=0.05)
            gabari = st.slider("Max Height (gabari, m)", 0.0, 24.5, 12.5, step=0.5)
            asking_total = st.number_input(
                "Asking Total Price (TL)",
                min_value=50000.0,
                max_value=500_000_000.0,
                value=7_200_000.0,
                step=100_000.0,
            )

        pred = utils.predict_single_location(
            model=state["model"],
            reference_df=df,
            median_pred_tl_m2=median_tl_m2,
            latitude=lat,
            longitude=lon,
            m2=m2,
            imar_durumu=imar,
            kaks_emsal=kaks,
            gabari=gabari,
            tapu_durumu=tapu,
            mahalle=sel_mah,
        )
        asking_unit = round(asking_total / m2, 2)
        pred_unit = pred["pred_tl_m2"]
        pred_total = pred["pred_total_tl"]
        diff_pct = round(((asking_unit - pred_unit) / max(pred_unit, 1.0)) * 100.0, 1)
        status = utils.classify_fair_price(diff_pct, tolerance=15.0)

        eval_result = {
            "title": f"Custom Parcel — {sel_mah} ({imar})",
            "lat": lat,
            "lon": lon,
            "m2": m2,
            "imar": imar,
            "kaks": kaks,
            "gabari": gabari,
            "tapu": tapu,
            "asking_unit": asking_unit,
            "asking_total": asking_total,
            "pred_unit": pred_unit,
            "pred_total": pred_total,
            "price_index": pred["price_index"],
            "diff_pct": diff_pct,
            "status": status,
        }

    if eval_result is None:
        return

    st.divider()
    verdict_cls = {
        "Underpriced": "verdict-under",
        "Fair": "verdict-fair",
        "Overpriced": "verdict-over",
    }[eval_result["status"]]
    verdict_icon = {
        "Underpriced": f"{_inline_svg_badge('#3c7568', 18)}UNDERPRICED (Potential Bargain)",
        "Fair": f"{_inline_svg_badge('#356070', 18)}FAIR PRICE (Within ±15% Market Band)",
        "Overpriced": f"{_inline_svg_badge('#965757', 18)}OVERPRICED (Above Market Estimate)",
    }[eval_result["status"]]

    fair_low = eval_result["pred_unit"] * 0.85
    fair_high = eval_result["pred_unit"] * 1.15
    delta_total = eval_result["asking_total"] - eval_result["pred_total"]

    st.markdown(
        f"""
        <div class="{verdict_cls}">
            <div style="font-size:1.25rem;font-weight:800;">{verdict_icon}</div>
            <div style="margin-top:4px;font-size:0.95rem;">
                <strong>{eval_result['title']}</strong> — Asking price is
                <strong>{eval_result['diff_pct']:+.1f}%</strong> compared to the ML-predicted value
                ({fmt_tl(delta_total)} difference on {eval_result['m2']:,.0f} m²).
            </div>
            <div style="margin-top:4px;font-size:0.86rem;opacity:0.9;">
                Fair Valuation Band (±15%): <strong>{fmt_tl_m2(fair_low)} – {fmt_tl_m2(fair_high)}</strong>
                &nbsp;|&nbsp; Land Price Index: <strong>{eval_result['price_index']:.1f}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2_col, m3, m4 = st.columns(4)
    m1.metric("Asking Unit Price", fmt_tl_m2(eval_result["asking_unit"]))
    m2_col.metric("ML Predicted Unit Price", fmt_tl_m2(eval_result["pred_unit"]))
    m3.metric(
        "Difference (%)",
        f"{eval_result['diff_pct']:+.1f}%",
        delta=eval_result["status"],
        delta_color="off",
    )
    m4.metric("Asking vs Predicted Total", fmt_tl(eval_result["asking_total"]), delta=f"{delta_total:+,.0f} TL")

    # Visual comparison bar chart + Mini Location Map
    chart_col, mini_map_col = st.columns([1.2, 1.0], gap="medium")
    with chart_col:
        comp_df = pd.DataFrame(
            [
                {"Category": "Fair Band Low (-15%)", "TL/m²": fair_low, "Color": "#9fb3c2"},
                {"Category": "ML Predicted Value", "TL/m²": eval_result["pred_unit"], "Color": "#356070"},
                {"Category": "Fair Band High (+15%)", "TL/m²": fair_high, "Color": "#9fb3c2"},
                {
                    "Category": "Asking Price",
                    "TL/m²": eval_result["asking_unit"],
                    "Color": "#3c7568"
                    if eval_result["status"] == "Underpriced"
                    else ("#965757" if eval_result["status"] == "Overpriced" else "#4a738a"),
                },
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
            .properties(height=250, title="Asking Price vs. Predicted Fair Valuation Band (±15%)")
        )
        st.altair_chart(bar, width="stretch")

    with mini_map_col:
        mini = folium.Map(
            location=[eval_result["lat"], eval_result["lon"]],
            zoom_start=14,
            tiles="OpenStreetMap" if use_osm else None,
            control_scale=True,
        )
        _add_offline_base_layers(mini, use_osm)
        pin_color = (
            "#3c7568"
            if eval_result["status"] == "Underpriced"
            else ("#965757" if eval_result["status"] == "Overpriced" else "#356070")
        )
        folium.Marker(
            location=[eval_result["lat"], eval_result["lon"]],
            tooltip=f"{eval_result['title']} | {eval_result['status']} ({eval_result['diff_pct']:+.1f}%)",
            icon=_folium_calm_pin(color=pin_color),
        ).add_to(mini)
        st_folium(mini, height=250, use_container_width=True, returned_objects=[], key="fair_price_mini_map")


# ---------------------------------------------------------------------------
# PAGE 3: Search & Best-Value Listings
# ---------------------------------------------------------------------------
def page_best_value_search(state: Dict[str, Any], use_osm: bool) -> None:
    st.subheader(":material/workspace_premium: Search & Best-Value Listings")
    st.caption(
        "Filter listings by budget, area, and zoning. Results are ranked by the lowest "
        "**Asking-to-Predicted Ratio** (best value relative to ML fair value)."
    )

    df = state["df"]
    median_tl_m2 = state["median_pred_tl_m2"]

    max_price_data = float(df["fiyat_tl"].max())
    min_m2_data = float(df["m2"].min())
    max_m2_data = float(df["m2"].max())

    c1, c2, c3, c4 = st.columns([1.2, 1.4, 1.2, 0.9])
    with c1:
        budget_max = max(max_price_data * 1.2, 50_000_000.0)
        budget_default = float(np.clip(min(12_000_000.0, max_price_data), 250_000.0, budget_max))
        max_budget = st.number_input(
            "Max Budget (TL)",
            min_value=250_000.0,
            max_value=budget_max,
            value=budget_default,
            step=500_000.0,
        )
    with c2:
        min_area_int = int(math.floor(min_m2_data))
        max_area_int = max(min_area_int + 100, int(math.ceil(max_m2_data)))
        default_hi_area = min(max(5000, min_area_int + 100), max_area_int)
        area_range = st.slider(
            "Area Range (m²)",
            min_value=min_area_int,
            max_value=max_area_int,
            value=(min_area_int, default_hi_area),
            step=50,
        )
    with c3:
        imar_filter = st.multiselect(
            "Zoning (imar_durumu)",
            options=utils.ALLOWED_IMAR,
            default=utils.ALLOWED_IMAR,
            key="bv_imar",
        )
    with c4:
        top_n = st.slider("Highlight Top Deals", 3, 20, 10)

    matches = df[
        (df["fiyat_tl"] <= max_budget)
        & (df["m2"] >= area_range[0])
        & (df["m2"] <= area_range[1])
        & (df["imar_durumu"].isin(imar_filter))
    ].copy()

    if matches.empty:
        st.warning("No listings match your current budget, area, and zoning filters.")
        return

    matches = matches.sort_values("ask_to_pred_ratio", ascending=True).reset_index(drop=True)
    matches.insert(0, "rank", np.arange(1, len(matches) + 1))
    top_deals = matches.head(top_n)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Matching Listings", f"{len(matches):,}")
    k2.metric(
        "Best Deal Ratio",
        f"{top_deals.iloc[0]['ask_to_pred_ratio']:.2f}x",
        delta=f"{top_deals.iloc[0]['price_diff_pct']:+.1f}%",
        delta_color="inverse",
    )
    k3.metric(
        "Underpriced Deals Found",
        f"{int((matches['fair_price_status'] == 'Underpriced').sum()):,}",
    )
    k4.metric(
        "Top Deal Parcel",
        f"{top_deals.iloc[0]['parcel_id']} ({top_deals.iloc[0]['mahalle']})",
    )

    # Map highlighting Top Best-Value listings
    m = folium.Map(
        location=[float(matches["latitude"].mean()), float(matches["longitude"].mean())],
        zoom_start=13,
        tiles="OpenStreetMap" if use_osm else None,
        control_scale=True,
    )
    _add_offline_base_layers(m, use_osm)

    # Background matching listings
    other = matches.iloc[top_n:]
    for row in other.itertuples():
        folium.CircleMarker(
            location=[float(row.latitude), float(row.longitude)],
            radius=5,
            color="#475569",
            weight=1,
            fill=True,
            fill_color="#94a3b8",
            fill_opacity=0.65,
            tooltip=f"#{row.rank} {row.parcel_id} | {row.mahalle} | Ratio: {row.ask_to_pred_ratio:.2f}x",
        ).add_to(m)

    # Highlighted Top-N Best Value Deals
    for row in top_deals.itertuples():
        popup_html = (
            f"<div style='font-family:Segoe UI,Arial,sans-serif;font-size:12px;min-width:215px;'>"
            f"<strong style='color:#27594f;'>Rank #{row.rank}: {row.parcel_id} ({row.mahalle})</strong><br/>"
            f"<b>Zoning:</b> {row.imar_durumu} | <b>Area:</b> {row.m2:,.0f} m²<br/>"
            f"<b>Asking Total:</b> {row.fiyat_tl:,.0f} TL ({row.tl_m2:,.0f} TL/m²)<br/>"
            f"<b>ML Predicted:</b> {row.pred_total_tl:,.0f} TL ({row.pred_tl_m2:,.0f} TL/m²)<br/>"
            f"<b>Ask / Pred Ratio:</b> <b>{row.ask_to_pred_ratio:.2f}x</b> ({row.price_diff_pct:+.1f}%)<br/>"
            f"<b>Price Index:</b> {row.price_index:.1f} | <b>Status:</b> {row.fair_price_status}"
            f"</div>"
        )
        folium.Marker(
            location=[float(row.latitude), float(row.longitude)],
            tooltip=f"#{row.rank} {row.parcel_id} | {row.mahalle} | Ratio: {row.ask_to_pred_ratio:.2f}x ({row.price_diff_pct:+.1f}%)",
            popup=folium.Popup(popup_html, max_width=290),
            icon=_folium_calm_pin(color="#3c7568", label=str(row.rank)),
        ).add_to(m)

    st_folium(
        m,
        height=430,
        use_container_width=True,
        returned_objects=[],
        key="best_value_map",
    )

    st.markdown(f"#### Ranked Best-Value Listings (Top {min(len(matches), 50)} shown)")
    display_cols = [
        "rank",
        "parcel_id",
        "mahalle",
        "imar_durumu",
        "m2",
        "fiyat_tl",
        "tl_m2",
        "pred_tl_m2",
        "price_index",
        "ask_to_pred_ratio",
        "price_diff_pct",
        "fair_price_status",
    ]
    st.dataframe(
        matches[display_cols].head(50).rename(
            columns={
                "rank": "Rank",
                "parcel_id": "Parcel ID",
                "mahalle": "Mahalle",
                "imar_durumu": "Zoning",
                "m2": "Area (m²)",
                "fiyat_tl": "Asking Total (TL)",
                "tl_m2": "Ask (TL/m²)",
                "pred_tl_m2": "Pred (TL/m²)",
                "price_index": "Price Index",
                "ask_to_pred_ratio": "Ask/Pred Ratio",
                "price_diff_pct": "Diff (%)",
                "fair_price_status": "Verdict",
            }
        ),
        width="stretch",
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# PAGE 4: What-If Scenario Simulation
# ---------------------------------------------------------------------------
def page_what_if(state: Dict[str, Any]) -> None:
    st.subheader(":material/tune: What-If Scenario Simulation")
    st.caption(
        "Simulate zoning upgrades (`kaks_emsal`, `gabari`, `imar_durumu`) or urban infrastructure "
        "projects (new park, new public transit station, improved road access) and evaluate the "
        "immediate predicted valuation impact."
    )

    df = state["df"]
    median_tl_m2 = state["median_pred_tl_m2"]

    parcel_options = [
        f"{r.parcel_id} | {r.mahalle} | {r.imar_durumu} | {r.m2:,.0f} m² | Emsal {r.kaks_emsal:.2f}"
        for r in df.itertuples()
    ]
    chosen = st.selectbox("Select Baseline Parcel", parcel_options)
    pid = chosen.split(" | ")[0]
    base_row = df[df["parcel_id"] == pid].iloc[0]

    base_pred_tl_m2 = float(base_row["pred_tl_m2"])
    base_pred_total = float(base_row["pred_total_tl"])
    base_index = float(base_row["price_index"])

    left, right = st.columns([1.15, 1.15], gap="large")

    with left:
        st.markdown("#### 1. Modify Parcel & Infrastructure Parameters")

        new_imar = st.selectbox(
            "Zoning (imar_durumu)",
            options=utils.ALLOWED_IMAR,
            index=utils.ALLOWED_IMAR.index(str(base_row["imar_durumu"]))
            if str(base_row["imar_durumu"]) in utils.ALLOWED_IMAR
            else 0,
        )
        new_tapu = st.selectbox(
            "Title Deed (tapu_durumu)",
            options=utils.ALLOWED_TAPU,
            index=utils.ALLOWED_TAPU.index(str(base_row["tapu_durumu"]))
            if str(base_row["tapu_durumu"]) in utils.ALLOWED_TAPU
            else 0,
        )
        base_kaks = float(base_row["kaks_emsal"])
        base_gabari = float(base_row["gabari"])
        kaks_max = max(3.0, math.ceil(base_kaks * 2.0) / 2.0)
        gabari_max = max(24.5, math.ceil(base_gabari + 5.0))

        new_kaks = st.slider(
            f"FAR / Emsal (Baseline: {base_kaks:.2f})",
            min_value=0.0,
            max_value=float(kaks_max),
            value=float(np.clip(base_kaks, 0.0, kaks_max)),
            step=0.05,
            key=f"wi_kaks_{pid}",
        )
        new_gabari = st.slider(
            f"Max Height / Gabari m (Baseline: {base_gabari:.1f} m)",
            min_value=0.0,
            max_value=float(gabari_max),
            value=float(np.clip(base_gabari, 0.0, gabari_max)),
            step=0.5,
            key=f"wi_gabari_{pid}",
        )

        st.markdown("**Urban Infrastructure Interventions (Quick Presets & Distance Sliders):**")
        p1, p2 = st.columns(2)
        add_park = p1.checkbox(":material/park: Add New Park Nearby (150 m)", key=f"wi_park_cb_{pid}")
        add_transit = p2.checkbox(":material/directions_bus: Add Public Transit Stop (150 m)", key=f"wi_bus_cb_{pid}")

        base_park_d = max(0.0, float(base_row["dist_park_m"]))
        base_bus_d = max(0.0, float(base_row["dist_bus_stop_m"]))
        base_road_d = max(0.0, float(base_row["dist_main_road_m"]))

        target_park_d = min(150.0, base_park_d) if add_park else base_park_d
        target_bus_d = min(150.0, base_bus_d) if add_transit else base_bus_d

        park_max = max(5000.0, math.ceil(base_park_d / 50.0) * 50.0)
        bus_max = max(5000.0, math.ceil(base_bus_d / 50.0) * 50.0)
        road_max = max(5000.0, math.ceil(base_road_d / 50.0) * 50.0)

        new_dist_park = st.slider(
            f"Distance to Nearest Park (Baseline: {base_park_d:,.0f} m)",
            min_value=0.0,
            max_value=float(park_max),
            value=float(np.clip(target_park_d, 0.0, park_max)),
            step=25.0,
            key=f"wi_park_{pid}_{add_park}",
        )
        new_dist_bus = st.slider(
            f"Distance to Public Transport Stop (Baseline: {base_bus_d:,.0f} m)",
            min_value=0.0,
            max_value=float(bus_max),
            value=float(np.clip(target_bus_d, 0.0, bus_max)),
            step=25.0,
            key=f"wi_bus_{pid}_{add_transit}",
        )
        new_dist_road = st.slider(
            f"Distance to Main Road (Baseline: {base_road_d:,.0f} m)",
            min_value=0.0,
            max_value=float(road_max),
            value=float(np.clip(base_road_d, 0.0, road_max)),
            step=25.0,
            key=f"wi_road_{pid}",
        )

    # Run Scenario Prediction
    scen_row = base_row.copy()
    scen_row["imar_durumu"] = new_imar
    scen_row["tapu_durumu"] = new_tapu
    scen_row["kaks_emsal"] = float(new_kaks)
    scen_row["gabari"] = float(new_gabari)
    scen_row["dist_park_m"] = float(new_dist_park)
    scen_row["dist_bus_stop_m"] = float(new_dist_bus)
    scen_row["dist_main_road_m"] = float(new_dist_road)
    if add_park:
        scen_row["ndvi"] = min(0.80, float(base_row["ndvi"]) + 0.08)

    scen_pred_tl_m2 = float(utils.predict_tl_m2(state["model"], pd.DataFrame([scen_row]))[0])
    scen_pred_total = round(scen_pred_tl_m2 * float(base_row["m2"]), 0)
    scen_index = round((scen_pred_tl_m2 / max(median_tl_m2, 1.0)) * 100.0, 1)

    delta_unit = scen_pred_tl_m2 - base_pred_tl_m2
    delta_total = scen_pred_total - base_pred_total
    pct_change = (delta_unit / max(base_pred_tl_m2, 1.0)) * 100.0
    delta_index = scen_index - base_index

    with right:
        st.markdown("#### 2. Scenario Valuation Impact")
        r1, r2 = st.columns(2)
        r1.metric("Baseline Predicted TL/m²", fmt_tl_m2(base_pred_tl_m2))
        r2.metric(
            "Simulated Predicted TL/m²",
            fmt_tl_m2(scen_pred_tl_m2),
            delta=f"{pct_change:+.1f}% ({delta_unit:+,.0f} TL/m²)",
        )

        r3, r4 = st.columns(2)
        r3.metric("Baseline Total Value", fmt_tl(base_pred_total))
        r4.metric(
            "Simulated Total Value",
            fmt_tl(scen_pred_total),
            delta=f"{delta_total:+,.0f} TL",
        )

        r5, r6 = st.columns(2)
        r5.metric("Baseline Price Index", f"{base_index:.1f}")
        r6.metric(
            "Simulated Price Index",
            f"{scen_index:.1f}",
            delta=f"{delta_index:+.1f} pts",
        )

        chart_df = pd.DataFrame(
            [
                {"Scenario": "Baseline", "Predicted TL/m²": base_pred_tl_m2, "Color": "#7c93a3"},
                {
                    "Scenario": "Simulated What-If",
                    "Predicted TL/m²": scen_pred_tl_m2,
                    "Color": "#3c7568" if delta_unit >= 0 else "#965757",
                },
            ]
        )
        bar = (
            alt.Chart(chart_df)
            .mark_bar(width=65, cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("Scenario:N", title=""),
                y=alt.Y("Predicted TL/m²:Q", title="Predicted Land Value (TL/m²)"),
                color=alt.Color("Color:N", scale=None, legend=None),
                tooltip=["Scenario", alt.Tooltip("Predicted TL/m²:Q", format=",.0f")],
            )
            .properties(height=270, title="Baseline vs. What-If Predicted Unit Value")
        )
        st.altair_chart(bar, width="stretch")

        # Summary of modified features
        changes = []
        if new_imar != str(base_row["imar_durumu"]):
            changes.append(f"Zoning: {base_row['imar_durumu']} → **{new_imar}**")
        if new_tapu != str(base_row["tapu_durumu"]):
            changes.append(f"Deed: {base_row['tapu_durumu']} → **{new_tapu}**")
        if abs(new_kaks - float(base_row["kaks_emsal"])) > 1e-6:
            changes.append(f"KAKS/Emsal: {base_row['kaks_emsal']:.2f} → **{new_kaks:.2f}**")
        if abs(new_gabari - float(base_row["gabari"])) > 1e-6:
            changes.append(f"Gabari: {base_row['gabari']:.1f} m → **{new_gabari:.1f} m**")
        if abs(new_dist_park - base_park_d) > 1.0:
            changes.append(f"Park Distance: {base_park_d:,.0f} m → **{new_dist_park:,.0f} m**")
        if abs(new_dist_bus - base_bus_d) > 1.0:
            changes.append(f"Transit Distance: {base_bus_d:,.0f} m → **{new_dist_bus:,.0f} m**")
        if abs(new_dist_road - base_road_d) > 1.0:
            changes.append(f"Main Road Distance: {base_road_d:,.0f} m → **{new_dist_road:,.0f} m**")

        if changes:
            st.info("**Active Scenario Modifications:**\n- " + "\n- ".join(changes))
        else:
            st.caption("Adjust any slider or checkbox on the left to simulate a scenario.")


# ---------------------------------------------------------------------------
# PAGE 5: Upload New Data & Retrain Model
# ---------------------------------------------------------------------------
def page_upload_and_retrain(state: Dict[str, Any]) -> None:
    st.subheader(":material/upload_file: Upload New Data & Retrain Model")
    st.caption(
        "Upload new validated Safranbolu parcel observations (CSV or GeoJSON) to expand "
        "the dataset, retrain the ML model locally, and regenerate all valuation & Price Index maps."
    )

    col_tmpl, col_rules = st.columns([1.0, 1.3], gap="medium")
    with col_tmpl:
        st.markdown("#### 1. Download CSV Template")
        st.write(
            "Use this clean template matching the required schema "
            "(strictly excludes `url`, `ilan_no`, and personal contact fields)."
        )
        template_csv = utils.generate_upload_template_csv()
        st.download_button(
            label="Download Safranbolu CSV Template",
            data=template_csv.encode("utf-8-sig"),
            file_name="safranbolu_parcel_upload_template.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

    with col_rules:
        st.markdown("#### Validation Rules Applied Locally")
        st.markdown(
            f"""
            - **Required Columns:** `latitude`, `longitude`, `mahalle`, `imar_durumu`, `m2`, `fiyat_tl`, `kaks_emsal`, `gabari`
            - **Allowed `imar_durumu`:** `{', '.join(utils.ALLOWED_IMAR)}`
            - **Safranbolu Bounds:** Lat `{utils.SAFRANBOLU_BOUNDS['lat_min']}–{utils.SAFRANBOLU_BOUNDS['lat_max']}`, Lon `{utils.SAFRANBOLU_BOUNDS['lon_min']}–{utils.SAFRANBOLU_BOUNDS['lon_max']}`
            - **Privacy Guard:** Files containing `url`, `ilan_url`, `ilan_no`, `phone`, `telefon`, or `email` are automatically rejected.
            """
        )

    st.divider()
    st.markdown("#### 2. Upload & Validate New Parcel File")
    uploaded = st.file_uploader(
        "Upload CSV or GeoJSON",
        type=["csv", "geojson", "json"],
        help="All validation and model retraining run 100% locally.",
    )

    validated_df: Optional[pd.DataFrame] = None
    if uploaded is not None:
        validated_df, errors, warnings = utils.validate_uploaded_data(
            file_name=uploaded.name,
            file_bytes=uploaded.getvalue(),
            reference_df=state["df"],
        )
        if errors:
            st.error(
                "Validation failed — please fix the issue(s) below and re-upload:",
                icon=":material/error:",
            )
            for err in errors:
                st.markdown(f"- :material/close: {err}")
        elif validated_df is not None:
            st.success(
                f"Validation passed! **{len(validated_df)}** new parcel(s) verified within "
                "Safranbolu bounds and ready for local retraining.",
                icon=":material/check_circle:",
            )
            for warn in warnings:
                st.warning(warn, icon=":material/info:")
            st.dataframe(
                validated_df[
                    [
                        "parcel_id",
                        "latitude",
                        "longitude",
                        "mahalle",
                        "imar_durumu",
                        "m2",
                        "fiyat_tl",
                        "tl_m2",
                        "kaks_emsal",
                        "gabari",
                        "tapu_durumu",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )

            if st.button(
                "Retrain Model with Validated Data",
                type="primary",
                icon=":material/autorenew:",
                width="stretch",
            ):
                with st.spinner("Retraining local Random Forest model and regenerating Price Index maps..."):
                    new_state, comparison = utils.retrain_with_new_data(state, validated_df)
                    st.session_state["dss_state"] = new_state
                    st.session_state["last_retrain_comparison"] = comparison
                st.success(
                    f"Model retrained locally! Active version is now "
                    f"**{comparison['after_version']}** ({comparison['after_timestamp']}). "
                    "All maps and predictions have been regenerated."
                )

    # Display Before vs. After Accuracy Comparison if retraining occurred
    comp = st.session_state.get("last_retrain_comparison")
    if comp is not None:
        st.divider()
        st.markdown("#### 3. Before vs. After Retraining Comparison")
        c1, c2, c3 = st.columns(3)
        c1.metric("New Model Version", comp["after_version"], delta=f"was {comp['before_version']}")
        c2.metric("Retraining Timestamp", comp["after_timestamp"])
        c3.metric("Total Parcels", f"{comp['after_n']:,}", delta=f"+{comp['added_n']} added")

        comp_table = pd.DataFrame(
            [
                {
                    "Metric": "Model Version",
                    "Before Update": comp["before_version"],
                    "After Update": comp["after_version"],
                    "Change": "Updated",
                },
                {
                    "Metric": "Timestamp",
                    "Before Update": comp["before_timestamp"],
                    "After Update": comp["after_timestamp"],
                    "Change": "—",
                },
                {
                    "Metric": "Dataset Size (Parcels)",
                    "Before Update": f"{comp['before_n']:,}",
                    "After Update": f"{comp['after_n']:,}",
                    "Change": f"+{comp['added_n']:,}",
                },
                {
                    "Metric": "R² (Test Set)",
                    "Before Update": f"{comp['before_r2']:.4f}",
                    "After Update": f"{comp['after_r2']:.4f}",
                    "Change": f"{comp['after_r2'] - comp['before_r2']:+.4f}",
                },
                {
                    "Metric": "RMSE (TL/m²)",
                    "Before Update": f"{comp['before_rmse']:,.2f}",
                    "After Update": f"{comp['after_rmse']:,.2f}",
                    "Change": f"{comp['after_rmse'] - comp['before_rmse']:+,.2f}",
                },
                {
                    "Metric": "MAE (TL/m²)",
                    "Before Update": f"{comp['before_mae']:,.2f}",
                    "After Update": f"{comp['after_mae']:,.2f}",
                    "Change": f"{comp['after_mae'] - comp['before_mae']:+,.2f}",
                },
                {
                    "Metric": "Study-Area Median (TL/m²)",
                    "Before Update": f"{comp['before_median_tl_m2']:,.0f}",
                    "After Update": f"{comp['after_median_tl_m2']:,.0f}",
                    "Change": f"{comp['after_median_tl_m2'] - comp['before_median_tl_m2']:+,.0f}",
                },
            ]
        )
        st.dataframe(comp_table, width="stretch", hide_index=True)

        if comp["persisted_to_disk"]:
            st.caption("Updated dataset, model (`model/best_model.pkl`), and metrics saved locally with backup.")
        else:
            st.caption("Running in Demo Mode: retrained model and updated predictions are active across all tabs in this session without overwriting real-data slots.")

    # Model History & Feature Importance
    st.divider()
    h_col, imp_col = st.columns([1.15, 1.0], gap="medium")
    with h_col:
        st.markdown("#### :material/history: Model Version History")
        hist_df = pd.DataFrame(st.session_state["dss_state"]["retrain_history"])
        st.dataframe(hist_df, width="stretch", hide_index=True)

    with imp_col:
        st.markdown("#### :material/bar_chart: Top Feature Importances")
        fi = st.session_state["dss_state"]["metrics"].get("feature_importances", {})
        if fi:
            fi_df = pd.DataFrame(
                [{"Feature": k, "Importance": v} for k, v in list(fi.items())[:10]]
            )
            chart = (
                alt.Chart(fi_df)
                .mark_bar(color="#356070", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    y=alt.Y("Feature:N", sort="-x", title=""),
                    x=alt.X("Importance:Q", title="Relative Importance"),
                    tooltip=["Feature", alt.Tooltip("Importance:Q", format=".3f")],
                )
                .properties(height=250)
            )
            st.altair_chart(chart, width="stretch")
        else:
            st.caption("Feature importances are available for tree-based local models.")


# ---------------------------------------------------------------------------
# PAGE 6: Download Valuation Results
# ---------------------------------------------------------------------------
def page_download_results(state: Dict[str, Any]) -> None:
    st.subheader(":material/download: Download Valuation Results")
    st.caption(
        "Filter the parcel valuation table and export predictions, Fair-Price classifications, "
        "and Land Price Index results as CSV or GIS-ready GeoJSON."
    )

    df = state["df"]
    median_tl_m2 = state["median_pred_tl_m2"]

    c1, c2, c3 = st.columns(3)
    with c1:
        imar_sel = st.multiselect(
            "Filter by Zoning (imar_durumu)",
            options=utils.ALLOWED_IMAR,
            default=utils.ALLOWED_IMAR,
            key="dl_imar",
        )
    with c2:
        status_sel = st.multiselect(
            "Filter by Fair-Price Status",
            options=["Underpriced", "Fair", "Overpriced"],
            default=["Underpriced", "Fair", "Overpriced"],
            key="dl_status",
        )
    with c3:
        idx_min, idx_max = float(df["price_index"].min()), float(df["price_index"].max())
        lo_idx = float(math.floor(idx_min))
        hi_idx = max(lo_idx + 1.0, float(math.ceil(idx_max)))
        idx_range = st.slider(
            "Land Price Index Range",
            min_value=lo_idx,
            max_value=hi_idx,
            value=(lo_idx, hi_idx),
        )

    export_df = df[
        df["imar_durumu"].isin(imar_sel)
        & df["fair_price_status"].isin(status_sel)
        & (df["price_index"] >= idx_range[0])
        & (df["price_index"] <= idx_range[1])
    ].copy()

    st.metric("Filtered Records Ready for Export", f"{len(export_df):,} parcels")

    if export_df.empty:
        st.warning("No rows match the selected export filters.")
        return

    mah_summary, _ = utils.build_mahalle_summary_and_geojson(export_df, median_tl_m2)

    b1, b2, b3 = st.columns(3)
    with b1:
        st.download_button(
            label="Download Valuation Results (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="safranbolu_valuation_results.csv",
            mime="text/csv",
            type="primary",
            icon=":material/download:",
            width="stretch",
        )
    with b2:
        st.download_button(
            label="Download GIS Points (GeoJSON)",
            data=utils.dataframe_to_geojson(export_df).encode("utf-8"),
            file_name="safranbolu_value_points.geojson",
            mime="application/geo+json",
            icon=":material/map:",
            width="stretch",
        )
    with b3:
        st.download_button(
            label="Download Mahalle Price Index (CSV)",
            data=mah_summary.to_csv(index=False).encode("utf-8-sig"),
            file_name="safranbolu_mahalle_price_index.csv",
            mime="text/csv",
            icon=":material/table_chart:",
            width="stretch",
        )

    st.markdown("#### Preview of Export Data")
    st.dataframe(export_df.head(100), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    state = get_system_state()
    page, use_osm = render_persistent_chrome(state)

    if page == NAV_OPTIONS[0]:
        page_valuation_map(state, use_osm)
    elif page == NAV_OPTIONS[1]:
        page_fair_price_check(state, use_osm)
    elif page == NAV_OPTIONS[2]:
        page_best_value_search(state, use_osm)
    elif page == NAV_OPTIONS[3]:
        page_what_if(state)
    elif page == NAV_OPTIONS[4]:
        page_upload_and_retrain(state)
    elif page == NAV_OPTIONS[5]:
        page_download_results(state)


if __name__ == "__main__":
    main()
