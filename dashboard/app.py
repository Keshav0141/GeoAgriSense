"""GeoAgriSense Streamlit dashboard.

    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import PATHS, SETTINGS  # noqa: E402

st.set_page_config(page_title="GeoAgriSense", layout="wide")


# The committed bundle (written by `src.export_dashboard_data`) lets the app run on a
# host that has never run the pipeline, e.g. Streamlit Community Cloud.
BUNDLE = PATHS.data / "dashboard"
RESULTS = BUNDLE / "anomaly_results.parquet"


@st.cache_data(show_spinner="Loading pipeline outputs…")
def load(version: float) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict, dict]:
    """`version` is the bundle's mtime, so a pipeline re-run invalidates the cache."""
    df = pd.read_parquet(RESULTS)
    for c in ("date", "month"):
        df[c] = pd.to_datetime(df[c])
    df["pixel_id"] = df["pixel_id"].astype(str)
    ms = pd.read_csv(BUNDLE / "monthly_summary.csv", parse_dates=["month"])
    summary = json.loads((BUNDLE / "model_summary.json").read_text())
    report = json.loads((BUNDLE / "feature_build_report.json").read_text())
    aoi = json.loads(gpd.read_file(BUNDLE / "study_area.geojson")[["geometry"]].to_crs(4326).to_json())
    return df, ms, summary, report, aoi


if not RESULTS.exists():
    st.error("No dashboard data found. Run `python run_pipeline.py` (its last step writes data/dashboard/).")
    st.stop()

df, ms, summary, report, aoi = load(RESULTS.stat().st_mtime)
months = sorted(df["month"].unique())

# --- Sidebar --------------------------------------------------------------
st.sidebar.title("GeoAgriSense")
st.sidebar.caption(f"{SETTINGS.district_name}, Tamil Nadu · DiCRA + NASA POWER")
default_month = pd.Timestamp(max(summary["top_months_by_flag_rate"], key=summary["top_months_by_flag_rate"].get))
month = st.sidebar.select_slider(
    "Month", options=months, value=np.datetime64(default_month) if np.datetime64(default_month) in months else months[-1],
    format_func=lambda m: pd.Timestamp(m).strftime("%Y-%m"),
)
month = pd.Timestamp(month)
layer = st.sidebar.radio("Colour samples by", ["NDVI z-score", "NDVI", "NDMI"])
only_flags = st.sidebar.checkbox("Show only Isolation Forest flags", value=False)
show_nonveg = st.sidebar.checkbox("Include non-vegetated pixels", value=False)

st.title("Satellite-based environmental context: " + SETTINGS.district_name)
st.caption("Exploratory anomaly detection. Flags mark pixels whose NDVI/NDMI, and their departure from "
           "the same month in other years, are unusual. They are **not** confirmed crop stress, disease or yield loss.")

# --- KPIs -----------------------------------------------------------------
row = ms.loc[ms["month"] == month]
r = row.iloc[0] if not row.empty else None
k = st.columns(5)
k[0].metric("Mean NDVI (vegetated)", f"{r.ndvi_mean:.3f}" if r is not None else "–",
            f"{r.mean_ndvi_z:+.2f} σ vs other years" if r is not None and pd.notna(r.mean_ndvi_z) else None)
k[1].metric("Mean NDMI", f"{r.ndmi_mean:.3f}" if r is not None and pd.notna(r.ndmi_mean) else "–")
k[2].metric("Rainfall (POWER)", f"{r.rainfall_mm:.0f} mm" if r is not None and pd.notna(r.rainfall_mm) else "–")
k[3].metric("Samples flagged", f"{int(r.n_flagged)} / {int(r.n_modelled)}" if r is not None else "–")
k[4].metric("z ≤ −2 (rule)", f"{int(r.n_low_ndvi_rule)}" if r is not None else "–")

# --- Map + trend ----------------------------------------------------------
left, right = st.columns([1.1, 1])
with left:
    d = df[df["month"] == month].dropna(subset=["ndvi"])
    if not show_nonveg:
        d = d[d["vegetated"].astype(bool)]
    if only_flags:
        d = d[d["anomaly"] == -1]
    col, lo, hi, cmap = {"NDVI z-score": ("ndvi_anomaly_z", -3, 3, "RdBu"),
                         "NDVI": ("ndvi", -0.1, 0.9, "RdYlGn"),
                         "NDMI": ("ndmi", -0.3, 0.6, "BrBG")}[layer]
    import matplotlib
    import matplotlib.colors as mcolors
    norm = mcolors.Normalize(lo, hi)
    cmap_f = matplotlib.colormaps[cmap]

    centre = [np.mean([d["latitude"].min(), d["latitude"].max()]) if len(d) else 10.75,
              np.mean([d["longitude"].min(), d["longitude"].max()]) if len(d) else 79.2]
    m = folium.Map(location=centre, zoom_start=9, tiles="OpenStreetMap")
    folium.GeoJson(aoi, style_function=lambda _: {"color": "#222", "weight": 1.5, "fillOpacity": 0}).add_to(m)
    if len(d) > 6000:
        d = d.sample(6000, random_state=0)
    for _, p in d.iterrows():
        v = p[col]
        colour = mcolors.to_hex(cmap_f(norm(v))) if pd.notna(v) else "#999999"
        flagged = p["anomaly"] == -1
        folium.CircleMarker(
            [p.latitude, p.longitude], radius=5 if flagged else 3, weight=1.2 if flagged else 0,
            color="#000" if flagged else colour, fill=True, fill_color=colour, fill_opacity=0.85,
            tooltip=(f"{p.pixel_id} · NDVI {p.ndvi:.3f} · z {p.ndvi_anomaly_z:.2f} · "
                     f"NDMI {p.ndmi:.3f}" + (" · FLAG" if flagged else "")),
        ).add_to(m)
    st.subheader(f"{layer}, {month:%Y-%m}")
    st_folium(m, height=520, use_container_width=True, returned_objects=[])
    st.caption("Black outline = Isolation Forest flag. Sample spacing ≈ "
               f"{SETTINGS.sample_stride} raster pixels.")

with right:
    st.subheader("District trend")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=ms["month"], y=ms["rainfall_mm"], name="Rainfall (mm)", marker_color="#2b6cb0",
                opacity=0.3, secondary_y=True)
    fig.add_scatter(x=ms["month"], y=ms["ndvi_mean"], name="NDVI", line=dict(color="#2f7d3a"))
    fig.add_scatter(x=ms["month"], y=ms["ndmi_mean"], name="NDMI", line=dict(color="#8e6c1f", dash="dash"))
    fig.add_vline(x=month, line_dash="dot", line_color="#c0392b")
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.15))
    fig.update_yaxes(title_text="Index", secondary_y=False)
    fig.update_yaxes(title_text="mm/month", secondary_y=True)
    st.plotly_chart(fig, use_container_width=True)

    fig2 = go.Figure(go.Bar(x=ms["month"], y=100 * ms["flag_rate"], marker_color="#c0392b"))
    fig2.add_vline(x=month, line_dash="dot")
    fig2.update_layout(height=200, margin=dict(l=10, r=10, t=30, b=10),
                       title=dict(text="% of modelled samples flagged", font=dict(size=13)))
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Pixel history")
    flagged_ids = d.loc[d["anomaly"] == -1, "pixel_id"].tolist()
    pid = st.selectbox("Pixel", flagged_ids or sorted(d["pixel_id"].unique())[:200])
    if pid:
        h = df[df["pixel_id"] == pid].sort_values("date")
        fig3 = go.Figure()
        fig3.add_scatter(x=h["date"], y=h["ndvi"], name="NDVI", line=dict(color="#2f7d3a"))
        fig3.add_scatter(x=h["date"], y=h["ndvi_baseline_mean"], name="Same-month baseline",
                         line=dict(color="#8a8a8a", dash="dot"))
        f = h[h["anomaly"] == -1]
        fig3.add_scatter(x=f["date"], y=f["ndvi"], mode="markers", name="Flag",
                         marker=dict(color="#c0392b", size=9, symbol="x"))
        fig3.update_layout(height=230, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.2))
        st.plotly_chart(fig3, use_container_width=True)

# --- Table + model ----------------------------------------------------------
st.subheader(f"Flagged samples, {month:%Y-%m}")
cols = ["pixel_id", "latitude", "longitude", "ndvi", "ndvi_baseline_mean", "ndvi_anomaly_z", "ndmi", "ndmi_anomaly_z",
        "rainfall_mm", "anomaly_score"]
tbl = df[(df["month"] == month) & (df["anomaly"] == -1)][cols].sort_values("anomaly_score")
st.dataframe(tbl.round(4), use_container_width=True, hide_index=True)
st.download_button("Download flagged rows (CSV)", tbl.to_csv(index=False), f"flags_{month:%Y-%m}.csv")

with st.expander("Model and sensitivity"):
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows modelled", f"{summary['n_rows_modelled']:,}")
    c2.metric("Flagged overall", f"{summary['n_flagged']:,} ({100 * summary['flag_rate']:.1f}%)")
    c3.metric("Seed stability (Jaccard)", f"{summary['seed_stability_jaccard']['mean']:.2f}")
    st.write("Features:", ", ".join(summary["features"]))
    st.write("Comparison with z ≤ −2 rule:", summary["low_ndvi_rule"])
    st.write("Ablation: with weather features (shows month-level confound):", summary["ablation_with_weather"])
    st.write("Ablation: without z-scores:", summary["ablation_without_z_scores"])
    st.write("Month-level weather context (Spearman):", summary["month_level_weather_context"])
    st.dataframe(pd.DataFrame(summary["sensitivity"]), hide_index=True)

with st.expander("Data provenance and limitations"):
    st.markdown(f"""
* **Vegetation**: DiCRA (NABARD / UNDP) monthly NDVI and NDMI composites via STAC
  `{SETTINGS.stac_url}`, clipped to the DiCRA {SETTINGS.district_name} district polygon.
* **Weather**: NASA POWER daily point data at ({SETTINGS.power_lat}, {SETTINGS.power_lon}),
  aggregated to months. A single ~50 km grid cell, so it is regional context, not field-scale weather.
* **Rows**: {report['rows']:,} pixel-months from {report['n_pixels']:,} sampled pixels and
  {report['n_ndvi_dates']} monthly composites.
* **Baseline**: same pixel, same calendar month, *other* years only (≥ {SETTINGS.min_baseline_years}).
* Isolation Forest is unsupervised; there is no ground truth to measure accuracy against.
* Monthly composites hide within-month events, and cloud handling is whatever DiCRA applied upstream.
""")
