"""GeoAgriSense interactive dashboard.

    streamlit run dashboard/app.py

Interactions
------------
* Click a point on the map            -> inspect that pixel's full history
* Lasso / box-select on the map       -> summarise a region
* Click a bar or point in the trends  -> jump to that month
* Click a row in the flagged table    -> inspect that pixel
* Upload a CSV of field samples       -> environmental context per sample
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import PATHS, SETTINGS  # noqa: E402

st.set_page_config(page_title="GeoAgriSense · Thanjavur", page_icon="🛰️", layout="wide")

BUNDLE = PATHS.data / "dashboard"
RESULTS = BUNDLE / "anomaly_results.parquet"
REPO = "https://github.com/Keshav0141/GeoAgriSense"
GREEN, BLUE, BROWN, RED, GREY, GOLD = "#2f7d3a", "#2b6cb0", "#8e6c1f", "#c0392b", "#8a8a8a", "#f5b700"
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

LAYERS = {
    "NDVI anomaly (z)": dict(col="ndvi_anomaly_z", scale="RdBu", rng=(-3, 3), unit="σ"),
    "NDMI anomaly (z)": dict(col="ndmi_anomaly_z", scale="BrBG", rng=(-3, 3), unit="σ"),
    "NDVI": dict(col="ndvi", scale="RdYlGn", rng=(-0.1, 0.9), unit=""),
    "NDMI": dict(col="ndmi", scale="BrBG", rng=(-0.3, 0.6), unit=""),
    "Anomaly score": dict(col="anomaly_score", scale="RdYlBu", rng=(-0.15, 0.15), unit=""),
}
BASEMAPS = {
    "Light": "carto-positron",
    "Streets": "open-street-map",
    "Dark": "carto-darkmatter",
    "Satellite (Esri)": "satellite",
}
ESRI = ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}")
EXAMPLE_LOCATIONS = pd.DataFrame({
    "sample_id": ["EXAMPLE-THANJAVUR", "EXAMPLE-KUMBAKONAM", "EXAMPLE-PATTUKKOTTAI", "EXAMPLE-CHENNAI"],
    "latitude": [10.787, 10.959, 10.423, 13.083],
    "longitude": [79.139, 79.384, 79.319, 80.270],
    "collected_at": ["2024-12-15", "2024-12-15", "2019-07-10", "2024-12-15"],
})


# ----------------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Loading 317k pixel-months…")
def load(version: float):
    """Read-only shared data. `version` (bundle mtime) busts the cache after a re-run."""
    df = pd.read_parquet(RESULTS)
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = pd.to_datetime(df["month"])
    df["pixel_id"] = df["pixel_id"].astype(str)
    df["mkey"] = df["month"].dt.strftime("%Y-%m")
    df["flag"] = df["anomaly"] == -1
    by_month = df.groupby("mkey").indices
    by_pixel = df.groupby("pixel_id").indices

    ms = pd.read_csv(BUNDLE / "monthly_summary.csv", parse_dates=["month"])
    ms["mkey"] = ms["month"].dt.strftime("%Y-%m")
    ms["rain_anom"] = ms["rainfall_mm"] - ms.groupby(ms["month"].dt.month)["rainfall_mm"].transform("mean")
    summary = json.loads((BUNDLE / "model_summary.json").read_text())
    report = json.loads((BUNDLE / "feature_build_report.json").read_text())
    aoi = json.loads((BUNDLE / "study_area.geojson").read_text())
    pixels = df.groupby("pixel_id")[["latitude", "longitude", "vegetated"]].first()
    return df, by_month, by_pixel, ms, summary, report, aoi, pixels


if not RESULTS.exists():
    st.error("No dashboard data found. Run `python run_pipeline.py`; its last step writes `data/dashboard/`.")
    st.stop()

df, BY_MONTH, BY_PIXEL, MS, SUMMARY, REPORT, AOI, PIXELS = load(RESULTS.stat().st_mtime)
MONTHS = sorted(BY_MONTH)
DEFAULT_MONTH = next(iter(SUMMARY["top_months_by_flag_rate"]), MONTHS[-1])


def month_rows(mkey: str) -> pd.DataFrame:
    return df.iloc[BY_MONTH[mkey]]


def pixel_rows(pid: str) -> pd.DataFrame:
    return df.iloc[BY_PIXEL[pid]].sort_values("date")


# ----------------------------------------------------------------------------- state + events
ss = st.session_state
ss.setdefault("month", DEFAULT_MONTH)
ss.setdefault("pixel", None)
ss.setdefault("region", None)


def _new_event(key: str, payload) -> bool:
    """True once per distinct selection, so a stale selection never overrides later input."""
    sig = json.dumps(payload, default=str, sort_keys=True)
    if ss.get(f"_sig_{key}") == sig:
        return False
    ss[f"_sig_{key}"] = sig
    return bool(payload)


def _points(key: str) -> list[dict]:
    try:
        return list(ss[key]["selection"]["points"])
    except Exception:  # noqa: BLE001
        return []


def _month_of(x) -> str | None:
    try:
        m = pd.Timestamp(x).strftime("%Y-%m")
        return m if m in BY_MONTH else None
    except Exception:  # noqa: BLE001
        return None


def handle_events() -> None:
    # Maps: one point -> pixel; many points (lasso/box) -> region.
    for key in ("map_sel", "cmp_sel"):
        pts = _points(key)
        if not _new_event(key, pts):
            continue
        order, curve = ss.get(f"_{key}_pixels", []), ss.get(f"_{key}_curve")
        pids = [order[p["point_index"]] for p in pts
                if p.get("curve_number") == curve and p.get("point_index", -1) < len(order)]
        if len(pids) == 1:
            ss.pixel, ss.region = pids[0], None
        elif len(pids) > 1:
            ss.region = sorted(set(pids))
    # Charts: click -> month.
    for key in ("trend_sel", "flagbar_sel", "wx_sel"):
        pts = _points(key)
        if _new_event(key, pts):
            m = _month_of(pts[0].get("customdata", [None])[0] if pts[0].get("customdata") else pts[0].get("x"))
            if m:
                ss.month = m
    # Table: row -> pixel.
    try:
        rows = list(ss["flag_table"]["selection"]["rows"])
    except Exception:  # noqa: BLE001
        rows = []
    if _new_event("flag_table", rows):
        order = ss.get("_table_pixels", [])
        if rows and rows[0] < len(order):
            ss.pixel, ss.region = order[rows[0]], None


handle_events()


def step_month(delta: int) -> None:
    i = MONTHS.index(ss.month) + delta
    ss.month = MONTHS[max(0, min(len(MONTHS) - 1, i))]


def clear_selection() -> None:
    ss.pixel, ss.region = None, None


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🛰️ GeoAgriSense")
    st.caption(f"{SETTINGS.district_name}, Tamil Nadu · DiCRA satellite + NASA POWER weather · 2019–2026")
    b1, b2 = st.columns(2)
    b1.button("◀ Prev", on_click=step_month, args=(-1,), width="stretch")
    b2.button("Next ▶", on_click=step_month, args=(1,), width="stretch")
    st.select_slider("Month", options=MONTHS, key="month")
    layer = st.radio("Colour map by", list(LAYERS), key="layer")
    basemap = st.selectbox("Basemap", list(BASEMAPS), key="basemap")
    point_size = st.slider("Point size", 3, 14, 9, key="psize")
    only_flags = st.toggle("Only Isolation Forest flags", key="only_flags")
    show_nonveg = st.toggle("Include non-vegetated pixels", key="nonveg")
    zr = st.slider("NDVI z range shown", -8.0, 8.0, (-8.0, 8.0), 0.5, key="zr")
    st.divider()
    if ss.pixel or ss.region:
        st.markdown(f"**Selected:** `{ss.pixel}`" if ss.pixel and not ss.region
                    else f"**Selected region:** {len(ss.region)} pixels")
        st.button("Clear selection", on_click=clear_selection, width="stretch")
    else:
        st.caption("Tip: click a point on the map, or use the lasso tool on the map toolbar to select a region.")
    st.divider()
    st.link_button("GitHub repository", REPO, width="stretch")

month = ss.month
mdf = month_rows(month)
row = MS.loc[MS["mkey"] == month]
r = row.iloc[0] if not row.empty else None

# ----------------------------------------------------------------------------- header
st.title(f"Satellite environmental context · {SETTINGS.district_name}")
st.caption("Exploratory anomaly detection on monthly DiCRA NDVI/NDMI composites. A flag means a pixel's vegetation "
           "is unusual for that place and season. It is **not** a confirmed crop-stress, disease or yield-loss label.")

k = st.columns(5)
k[0].metric("Mean NDVI", f"{r.ndvi_mean:.3f}" if r is not None else "–",
            f"{r.mean_ndvi_z:+.2f} σ vs other years" if r is not None and pd.notna(r.mean_ndvi_z) else None,
            border=True, help="Vegetated pixels. Delta = mean z-score versus the same month in other years.")
k[1].metric("Mean NDMI", f"{r.ndmi_mean:.3f}" if r is not None and pd.notna(r.ndmi_mean) else "–",
            border=True, help="Vegetation moisture index.")
k[2].metric("Rainfall", f"{r.rainfall_mm:.0f} mm" if r is not None and pd.notna(r.rainfall_mm) else "–",
            f"{r.rain_anom:+.0f} mm vs usual" if r is not None and pd.notna(r.rain_anom) else None,
            border=True, help="NASA POWER, one point for the district: regional context only.")
k[3].metric("Flagged pixels", f"{int(r.n_flagged)}" if r is not None else "–",
            f"{r.flag_rate:.1%} of {int(r.n_modelled):,}" if r is not None and r.n_modelled else None,
            delta_color="off", border=True, help="Isolation Forest flags this month.")
k[4].metric("Valid coverage", f"{r.ndvi_valid_fraction:.0%}" if r is not None else "–",
            border=True, help="Share of sampled pixels with valid NDVI (clouds / gaps reduce this).")


# ----------------------------------------------------------------------------- helpers: figures
def base_map_layout(fig: go.Figure, height: int, uirev: str) -> None:
    style = BASEMAPS[basemap]
    layers = [{"source": AOI, "type": "line", "color": "#111" if style != "carto-darkmatter" else "#eee",
               "line": {"width": 1.6}}]
    if style == "satellite":
        layers.insert(0, {"below": "traces", "sourcetype": "raster", "source": [ESRI],
                          "sourceattribution": "Imagery © Esri, Maxar, Earthstar Geographics"})
        style = "white-bg"
    fig.update_layout(
        map=dict(style=style, center=dict(lat=10.66, lon=79.17), zoom=8.25, layers=layers),
        height=height, margin=dict(l=0, r=0, t=0, b=0), uirevision=uirev,
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.75)", font=dict(color="#111")),
    )


def sample_map(d: pd.DataFrame, col: str, scale: str, rng: tuple, title: str, key: str,
               height: int = 600, show_flags: bool = True,
               hover: tuple[list[str], str] | None = None) -> None:
    fig = go.Figure()
    if show_flags and d["flag"].any():
        fl = d[d["flag"]]
        fig.add_trace(go.Scattermap(lat=fl["latitude"], lon=fl["longitude"], mode="markers",
                                    marker=dict(size=point_size + 6, color="black"), hoverinfo="skip",
                                    name="Isolation Forest flag"))
    sel = []
    if ss.region:
        sel = ss.region
    elif ss.pixel:
        sel = [ss.pixel]
    if sel:
        sp = PIXELS.loc[PIXELS.index.intersection(sel)]
        fig.add_trace(go.Scattermap(lat=sp["latitude"], lon=sp["longitude"], mode="markers",
                                    marker=dict(size=point_size + 12, color=GOLD), hoverinfo="skip",
                                    name="Selected"))
    if hover is None:
        flag_txt = np.where(d["flag"], "⚑ FLAGGED", "")
        cd = np.column_stack([d["pixel_id"], d["ndvi"], d["ndvi_anomaly_z"], d["ndmi"], d["ndmi_anomaly_z"],
                              d["anomaly_score"], flag_txt]).astype(object)
        tmpl = ("<b>%{customdata[0]}</b> %{customdata[6]}<br>"
                "NDVI %{customdata[1]:.3f} (z %{customdata[2]:.2f})<br>"
                "NDMI %{customdata[3]:.3f} (z %{customdata[4]:.2f})<br>"
                "score %{customdata[5]:.3f}<extra></extra>")
    else:
        cd = d[hover[0]].to_numpy(dtype=object)
        tmpl = hover[1]
    fig.add_trace(go.Scattermap(
        lat=d["latitude"], lon=d["longitude"], mode="markers", name="Sampled pixels",
        marker=dict(size=point_size, color=d[col], colorscale=scale, cmin=rng[0], cmax=rng[1],
                    colorbar=dict(title=dict(text=title, side="right"), thickness=12, len=0.6, x=0.99)),
        customdata=cd, unselected=dict(marker=dict(opacity=1)), hovertemplate=tmpl,
    ))
    base_map_layout(fig, height, uirev=key)
    ss[f"_{key}_pixels"] = d["pixel_id"].tolist()
    ss[f"_{key}_curve"] = len(fig.data) - 1
    st.plotly_chart(fig, key=key, on_select="rerun", selection_mode=("points", "box", "lasso"),
                    config={"scrollZoom": True, "displaylogo": False}, width="stretch")


def pixel_history(pid: str) -> None:
    h = pixel_rows(pid).copy()
    h["cm"] = h["date"].dt.month
    g = h.groupby("cm")["ndvi"]
    h["band_mean"], h["band_sd"] = g.transform("mean"), g.transform("std")
    cur = h[h["mkey"] == month]
    lat, lon = PIXELS.loc[pid, ["latitude", "longitude"]]

    c = [col for pair in (st.columns(2), st.columns(2)) for col in pair]
    if not cur.empty:
        x = cur.iloc[0]
        c[0].metric("NDVI", f"{x.ndvi:.3f}" if pd.notna(x.ndvi) else "–",
                    f"{x.ndvi_anomaly_z:+.2f} σ" if pd.notna(x.ndvi_anomaly_z) else None, border=True)
        c[1].metric("NDMI", f"{x.ndmi:.3f}" if pd.notna(x.ndmi) else "–",
                    f"{x.ndmi_anomaly_z:+.2f} σ" if pd.notna(x.ndmi_anomaly_z) else None, border=True)
        c[2].metric("Usual NDVI", f"{x.ndvi_baseline_mean:.3f}" if pd.notna(x.ndvi_baseline_mean) else "–",
                    help="Mean for this calendar month in other years", border=True)
        c[3].metric("Status", "⚑ Flagged" if x.flag else ("Not modelled" if pd.isna(x.anomaly) else "Normal"),
                    f"score {x.anomaly_score:.3f}" if pd.notna(x.anomaly_score) else None,
                    delta_color="off", border=True)
    st.caption(f"`{pid}` · {lat:.4f} N, {lon:.4f} E · "
               f"[open in Google Maps](https://www.google.com/maps/search/?api=1&query={lat:.5f},{lon:.5f})"
               + ("" if PIXELS.loc[pid, "vegetated"] else " · non-vegetated pixel (excluded from model)"))

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.06)
    fig.add_scatter(x=h["date"], y=h["band_mean"] + h["band_sd"], line=dict(width=0), showlegend=False,
                    hoverinfo="skip", row=1, col=1)
    fig.add_scatter(x=h["date"], y=h["band_mean"] - h["band_sd"], line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(138,138,138,0.25)", name="Usual range (±1 sd)", hoverinfo="skip", row=1, col=1)
    fig.add_scatter(x=h["date"], y=h["ndvi"], name="NDVI", line=dict(color=GREEN, width=2), row=1, col=1,
                    hovertemplate="%{x|%b %Y}: NDVI %{y:.3f}<extra></extra>")
    f = h[h["flag"]]
    fig.add_scatter(x=f["date"], y=f["ndvi"], mode="markers", name="Flag",
                    marker=dict(color=RED, size=10, symbol="x"), row=1, col=1)
    fig.add_bar(x=h["date"], y=h["ndmi_anomaly_z"], name="NDMI z",
                marker_color=np.where(h["ndmi_anomaly_z"] < 0, BROWN, BLUE), row=2, col=1)
    fig.add_vline(x=pd.Timestamp(month + "-15"), line_dash="dot", line_color=RED)
    fig.update_yaxes(title_text="NDVI", row=1, col=1)
    fig.update_yaxes(title_text="NDMI z", row=2, col=1)
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="top", y=-0.08, x=0))
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def region_summary(pids: list[str]) -> None:
    sub = df.iloc[np.concatenate([BY_PIXEL[p] for p in pids])]
    veg = sub[sub["vegetated"]]
    ts = veg.groupby("month").agg(ndvi=("ndvi", "mean"), z=("ndvi_anomaly_z", "mean"),
                                  n_flags=("flag", "sum")).reset_index()
    cur = ts[ts["month"].dt.strftime("%Y-%m") == month]
    c = st.columns(3)
    c[0].metric("Pixels", f"{len(pids):,}", border=True)
    c[1].metric("NDVI z now", f"{cur.z.iloc[0]:+.2f}" if len(cur) and pd.notna(cur.z.iloc[0]) else "–",
                border=True, help="Mean NDVI z of the region this month")
    c[2].metric("Flags, all months", f"{int(ts.n_flags.sum()):,}", border=True)
    fig = go.Figure()
    fig.add_scatter(x=MS["month"], y=MS["mean_ndvi_z"], name="District", line=dict(color=GREY, dash="dot"))
    fig.add_scatter(x=ts["month"], y=ts["z"], name="Selected region", line=dict(color=GREEN, width=2))
    fig.add_hline(y=0, line_color=GREY, line_width=0.5)
    fig.add_vline(x=pd.Timestamp(month + "-15"), line_dash="dot", line_color=RED)
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Mean NDVI z",
                      title=dict(text="Region vs district: NDVI anomaly over time", font=dict(size=13)),
                      legend=dict(orientation="h", yanchor="top", y=-0.1, x=0), hovermode="x unified")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


# ----------------------------------------------------------------------------- tabs
tab_map, tab_trend, tab_cmp, tab_field, tab_model, tab_about = st.tabs(
    ["🗺️ Map explorer", "📈 Trends", "🔀 Compare months", "🧪 Field samples", "🤖 Model", "ℹ️ About & data"])

# --- Map explorer -------------------------------------------------------------
with tab_map:
    L = LAYERS[layer]
    d = mdf.dropna(subset=["ndvi"])
    if not show_nonveg:
        d = d[d["vegetated"]]
    if only_flags:
        d = d[d["flag"]]
    z = d["ndvi_anomaly_z"]
    d = d[z.isna() | z.between(*zr)] if zr != (-8.0, 8.0) else d

    left, right = st.columns([1.35, 1], gap="medium")
    with left:
        st.subheader(f"{layer} · {month}")
        sample_map(d, L["col"], L["scale"], L["rng"], f"{layer}", key="map_sel")
        st.caption(f"{len(d):,} pixels shown · black ring = Isolation Forest flag · gold = selected · "
                   "scroll to zoom · lasso/box tools in the map toolbar select a region.")
    with right:
        if ss.region:
            st.subheader("Region summary")
            region_summary(ss.region)
        else:
            pid = ss.pixel
            if pid is None:
                cand = mdf[mdf["flag"]].sort_values("anomaly_score")
                pid = cand["pixel_id"].iloc[0] if len(cand) else mdf["pixel_id"].iloc[0]
                st.subheader("Most unusual pixel this month")
                st.caption("Click any point on the map to inspect it instead.")
            else:
                st.subheader("Pixel inspector")
            pixel_history(pid)

    st.subheader(f"Flagged pixels · {month}")
    tbl = (mdf[mdf["flag"]][["pixel_id", "latitude", "longitude", "ndvi", "ndvi_baseline_mean", "ndvi_anomaly_z",
                             "ndmi", "ndmi_anomaly_z", "anomaly_score"]]
           .sort_values("anomaly_score").reset_index(drop=True))
    ss["_table_pixels"] = tbl["pixel_id"].tolist()
    if tbl.empty:
        st.info("No flagged pixels this month.")
    else:
        st.dataframe(
            tbl, key="flag_table", on_select="rerun", selection_mode="single-row", hide_index=True,
            width="stretch", height=300,
            column_config={
                "pixel_id": "Pixel",
                "latitude": st.column_config.NumberColumn("Lat", format="%.4f"),
                "longitude": st.column_config.NumberColumn("Lon", format="%.4f"),
                "ndvi": st.column_config.NumberColumn("NDVI", format="%.3f"),
                "ndvi_baseline_mean": st.column_config.NumberColumn("Usual NDVI", format="%.3f"),
                "ndvi_anomaly_z": st.column_config.NumberColumn("NDVI z", format="%.2f"),
                "ndmi": st.column_config.NumberColumn("NDMI", format="%.3f"),
                "ndmi_anomaly_z": st.column_config.NumberColumn("NDMI z", format="%.2f"),
                "anomaly_score": st.column_config.ProgressColumn(
                    "Anomaly score", format="%.3f", min_value=float(df["anomaly_score"].min()), max_value=0.0),
            },
        )
        st.download_button("⬇ Download flagged pixels (CSV)", tbl.to_csv(index=False), f"flags_{month}.csv",
                           mime="text/csv")
        st.caption("Click a row to inspect that pixel.")

# --- Trends -----------------------------------------------------------------
with tab_trend:
    st.subheader("District trend")
    st.caption("Click any point or bar to jump to that month. Drag the range slider to zoom.")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=MS["month"], y=MS["rainfall_mm"], name="Rainfall (mm)", marker_color=BLUE, opacity=0.3,
                secondary_y=True, customdata=MS[["mkey"]], unselected=dict(marker=dict(opacity=0.3)),
                hovertemplate="%{x|%b %Y}: %{y:.0f} mm<extra></extra>")
    fig.add_scatter(x=MS["month"], y=MS["ndvi_p90"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=MS["month"], y=MS["ndvi_p10"], line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(47,125,58,0.15)", name="NDVI P10–P90", hoverinfo="skip")
    fig.add_scatter(x=MS["month"], y=MS["ndvi_mean"], name="NDVI", line=dict(color=GREEN, width=2),
                    customdata=MS[["mkey"]], mode="lines+markers", marker=dict(size=5),
                    unselected=dict(marker=dict(opacity=1)), hovertemplate="%{x|%b %Y}: NDVI %{y:.3f}<extra></extra>")
    fig.add_scatter(x=MS["month"], y=MS["ndmi_mean"], name="NDMI", line=dict(color=BROWN, dash="dash"),
                    customdata=MS[["mkey"]], unselected=dict(marker=dict(opacity=1)),
                    hovertemplate="%{x|%b %Y}: NDMI %{y:.3f}<extra></extra>")
    fig.add_vline(x=pd.Timestamp(month + "-15"), line_dash="dot", line_color=RED)
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.1),
                      xaxis=dict(rangeslider=dict(visible=True, thickness=0.07)), hovermode="closest")
    fig.update_yaxes(title_text="Index value", secondary_y=False)
    fig.update_yaxes(title_text="mm / month", secondary_y=True, showgrid=False)
    st.plotly_chart(fig, key="trend_sel", on_select="rerun", selection_mode="points", width="stretch",
                    config={"displaylogo": False})

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Share of pixels flagged by month** · click a bar")
        colors = np.where(MS["mkey"] == month, RED, "#e8a29a")
        fb = go.Figure(go.Bar(x=MS["month"], y=100 * MS["flag_rate"], marker_color=colors,
                              customdata=MS[["mkey"]], unselected=dict(marker=dict(opacity=1)),
                              hovertemplate="%{x|%b %Y}: %{y:.1f}% flagged<extra></extra>"))
        fb.add_hline(y=100 * SUMMARY["parameters"]["contamination"], line_dash="dot", line_color=GREY,
                     annotation_text="overall rate", annotation_position="top left")
        fb.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="% flagged")
        st.plotly_chart(fb, key="flagbar_sel", on_select="rerun", selection_mode="points", width="stretch",
                        config={"displaylogo": False})
    with c2:
        st.markdown("**Calendar of NDVI anomaly** · year × month, mean z")
        cal = MS.assign(y=MS["month"].dt.year, m=MS["month"].dt.month).pivot(index="y", columns="m",
                                                                               values="mean_ndvi_z")
        cal = cal.reindex(columns=range(1, 13))
        hm = go.Figure(go.Heatmap(z=cal.values, x=MONTH_NAMES, y=cal.index.astype(str), colorscale="RdBu",
                                  zmid=0, zmin=-2.5, zmax=2.5, colorbar=dict(title="z", thickness=10),
                                  hovertemplate="%{x} %{y}: z %{z:.2f}<extra></extra>"))
        hm.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"))
        st.plotly_chart(hm, width="stretch", config={"displaylogo": False})

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Seasonal cycle by year** · click legend entries to show or hide years")
        sc = MS.assign(year=MS["month"].dt.year.astype(str), cm=MS["month"].dt.month)
        fs = px.line(sc, x="cm", y="ndvi_mean", color="year", markers=True,
                     color_discrete_sequence=px.colors.sequential.Viridis)
        fs.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(
            tickmode="array", tickvals=list(range(1, 13)), ticktext=MONTH_NAMES, title=None),
            yaxis_title="Mean NDVI", legend_title=None)
        st.plotly_chart(fs, width="stretch", config={"displaylogo": False})
    with c4:
        st.markdown("**Rainfall anomaly vs vegetation anomaly** · each dot a month · click to open it")
        wx = MS.dropna(subset=["mean_ndvi_z", "rain_anom"])
        fw = px.scatter(wx, x="rain_anom", y="mean_ndvi_z", color=wx["month"].dt.month.map(
            lambda m: MONTH_NAMES[m - 1]), custom_data=["mkey"], hover_name="mkey",
            labels={"rain_anom": "Rainfall anomaly (mm)", "mean_ndvi_z": "Mean NDVI z", "color": "Month"},
            category_orders={"color": MONTH_NAMES})
        fw.update_traces(marker=dict(size=9), unselected=dict(marker=dict(opacity=1)))
        cur_wx = wx[wx["mkey"] == month]
        if len(cur_wx):
            fw.add_scatter(x=cur_wx["rain_anom"], y=cur_wx["mean_ndvi_z"], mode="markers", showlegend=False,
                           marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color=RED, width=2)),
                           hoverinfo="skip")
        rho = SUMMARY["month_level_weather_context"]["spearman_ndvi_z_vs_rain_anomaly_lag0"]["rho"]
        fw.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10),
                         title=dict(text=f"Spearman ρ = {rho:.2f} (weak)", font=dict(size=12)))
        st.plotly_chart(fw, key="wx_sel", on_select="rerun", selection_mode="points", width="stretch",
                        config={"displaylogo": False})

# --- Compare months -----------------------------------------------------------
with tab_cmp:
    st.subheader("Compare two months")
    prev_year = (pd.Timestamp(month + "-01") - pd.DateOffset(years=1)).strftime("%Y-%m")
    c1, c2, c3 = st.columns([1, 1, 1])
    ma = c1.selectbox("Month A", MONTHS, index=MONTHS.index(prev_year) if prev_year in MONTHS else 0)
    mb = c2.selectbox("Month B", MONTHS, index=MONTHS.index(month))
    var = c3.radio("Index", ["ndvi", "ndmi"], horizontal=True, format_func=str.upper, key="cmp_var")
    a = month_rows(ma).set_index("pixel_id")[var].rename("val_a")
    b = month_rows(mb).set_index("pixel_id")
    cd = b[["latitude", "longitude", "vegetated", "flag", var]].rename(columns={var: "val_b"}).join(a)
    cd["change"] = cd["val_b"] - cd["val_a"]
    cd = cd[cd["vegetated"]].dropna(subset=["change"]).reset_index()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Mean {var.upper()} change", f"{cd['change'].mean():+.3f}" if len(cd) else "–", border=True)
    m2.metric("Pixels down > 0.1", f"{(cd['change'] < -0.1).mean():.0%}" if len(cd) else "–", border=True)
    m3.metric("Pixels up > 0.1", f"{(cd['change'] > 0.1).mean():.0%}" if len(cd) else "–", border=True)
    m4.metric("Pixels compared", f"{len(cd):,}", border=True)
    left, right = st.columns([1.35, 1], gap="medium")
    with left:
        st.caption(f"Colour = {var.upper()} in {mb} minus {ma}. Click a pixel to inspect it in the Map explorer tab.")
        sample_map(cd, "change", "RdBu", (-0.4, 0.4), f"Δ {var.upper()}", key="cmp_sel", height=520,
                   show_flags=False, hover=(["pixel_id", "change", "val_a", "val_b"],
                                            "<b>%{customdata[0]}</b><br>change %{customdata[1]:+.3f}<br>"
                                            f"{ma}: " + "%{customdata[2]:.3f}<br>" + f"{mb}: " +
                                            "%{customdata[3]:.3f}<extra></extra>"))
    with right:
        hist = px.histogram(cd, x="change", nbins=60, color_discrete_sequence=[GREEN])
        hist.add_vline(x=0, line_color=GREY)
        hist.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), bargap=0.05,
                           title=dict(text=f"Distribution of {var.upper()} change", font=dict(size=13)),
                           xaxis_title=f"{var.upper()} {mb} − {ma}", yaxis_title="pixels")
        st.plotly_chart(hist, width="stretch", config={"displaylogo": False})
        pa, pb = MS.set_index("mkey").reindex([ma, mb])[["ndvi_mean", "ndmi_mean", "rainfall_mm", "mean_ndvi_z"]]\
            .T.values.T
        st.dataframe(pd.DataFrame({"Month A": pa, "Month B": pb},
                                  index=["Mean NDVI", "Mean NDMI", "Rainfall (mm)", "Mean NDVI z"]).round(3),
                     width="stretch")

# --- Field samples -------------------------------------------------------------
with tab_field:
    st.subheader("Environmental context for field samples")
    st.markdown(
        "Upload a CSV of on-site test records with `sample_id, latitude, longitude, collected_at` "
        "(extra columns such as test results are kept). Each sample is matched to the **nearest sampled "
        "pixel** (≈ 1 km grid) and the **composite for its collection month**. For exact-pixel values, run "
        "`python -m src.integrate_field_samples` locally. Files are processed in memory and not stored.")
    tmpl = "sample_id,latitude,longitude,collected_at,sample_type,test_type,result_value,result_unit\n"
    c1, c2 = st.columns([2, 1])
    up = c1.file_uploader("Samples CSV", type=["csv"], key="field_csv")
    c2.download_button("⬇ Download CSV template", tmpl, "field_samples_template.csv", mime="text/csv",
                       width="stretch")
    use_example = c2.button("Try example locations", width="stretch",
                            help="Four example coordinates and dates, no test results.")
    if use_example:
        ss["field_df"] = EXAMPLE_LOCATIONS.copy()
    if up is not None:
        try:
            ss["field_df"] = pd.read_csv(up).head(5000)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read CSV: {exc}")

    samples = ss.get("field_df")
    if samples is not None:
        missing = [c for c in ("sample_id", "latitude", "longitude", "collected_at") if c not in samples.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            s = samples.copy()
            s["latitude"] = pd.to_numeric(s["latitude"], errors="coerce")
            s["longitude"] = pd.to_numeric(s["longitude"], errors="coerce")
            s["collected_at"] = pd.to_datetime(s["collected_at"], errors="coerce")
            plat, plon = np.radians(PIXELS["latitude"].values), np.radians(PIXELS["longitude"].values)
            near, dist = [], []
            for la, lo in zip(np.radians(s["latitude"].fillna(0)), np.radians(s["longitude"].fillna(0))):
                hav = (np.sin((plat - la) / 2) ** 2 + np.cos(la) * np.cos(plat) * np.sin((plon - lo) / 2) ** 2)
                dk = 2 * 6371 * np.arcsin(np.sqrt(hav))
                i = int(np.argmin(dk))
                near.append(PIXELS.index[i])
                dist.append(float(dk[i]))
            s["nearest_pixel"], s["distance_km"] = near, np.round(dist, 3)
            s["mkey"] = s["collected_at"].dt.strftime("%Y-%m")
            look = df.set_index(["pixel_id", "mkey"])[
                ["ndvi", "ndvi_baseline_mean", "ndvi_anomaly_z", "ndmi", "ndmi_anomaly_z", "flag"]]
            keys = list(zip(s["nearest_pixel"], s["mkey"]))
            ctx = look.reindex(keys).reset_index(drop=True)
            s = pd.concat([s.reset_index(drop=True), ctx], axis=1)
            s = s.merge(MS[["mkey", "rainfall_mm", "rain_anom"]], on="mkey", how="left")

            def qa(x) -> str:
                if pd.isna(x["latitude"]) or pd.isna(x["longitude"]):
                    return "bad coordinates"
                if pd.isna(x["collected_at"]):
                    return "bad timestamp"
                if x["distance_km"] > 1.5:
                    return "outside study area"
                if x["mkey"] not in BY_MONTH:
                    return "no composite for that month"
                if pd.isna(x["ndvi"]):
                    return "no valid satellite value"
                return "ok"

            s["qa"] = s.apply(qa, axis=1)
            outside = s["qa"] != "ok"
            s.loc[outside, ["ndvi", "ndvi_baseline_mean", "ndvi_anomaly_z", "ndmi", "ndmi_anomaly_z"]] = np.nan
            s = s.drop(columns=["mkey"]).rename(columns={"flag": "pixel_flagged", "rain_anom": "rainfall_anomaly_mm"})
            q = s["qa"].value_counts()
            c = st.columns(3)
            c[0].metric("Samples", f"{len(s):,}", border=True)
            c[1].metric("With context", f"{int(q.get('ok', 0)):,}", border=True)
            c[2].metric("Need attention", f"{int(len(s) - q.get('ok', 0)):,}", border=True)
            ok = s[s["qa"] == "ok"]
            if len(ok):
                fm = go.Figure(go.Scattermap(
                    lat=ok["latitude"], lon=ok["longitude"], mode="markers+text", text=ok["sample_id"],
                    textposition="top right", marker=dict(size=14, color=ok["ndvi_anomaly_z"], colorscale="RdBu",
                                                          cmin=-3, cmax=3, colorbar=dict(title="NDVI z", thickness=10)),
                    hovertemplate="%{text}<br>NDVI z %{marker.color:.2f}<extra></extra>"))
                base_map_layout(fm, 380, uirev="field")
                st.plotly_chart(fm, width="stretch", config={"displaylogo": False})
            st.dataframe(s, hide_index=True, width="stretch", column_config={
                "collected_at": st.column_config.DatetimeColumn(format="YYYY-MM-DD"),
                "ndvi": st.column_config.NumberColumn(format="%.3f"),
                "ndvi_baseline_mean": st.column_config.NumberColumn(format="%.3f"),
                "ndvi_anomaly_z": st.column_config.NumberColumn(format="%.2f"),
                "ndmi": st.column_config.NumberColumn(format="%.3f"),
                "ndmi_anomaly_z": st.column_config.NumberColumn(format="%.2f"),
                "rainfall_mm": st.column_config.NumberColumn(format="%.0f"),
                "rainfall_anomaly_mm": st.column_config.NumberColumn(format="%+.0f")})
            st.download_button("⬇ Download samples with context", s.to_csv(index=False),
                               "samples_with_context.csv", mime="text/csv")

# --- Model --------------------------------------------------------------------
with tab_model:
    S = SUMMARY
    st.subheader("Isolation Forest: what it flags and how stable it is")
    c = st.columns(4)
    c[0].metric("Pixel-months modelled", f"{S['n_rows_modelled']:,}", border=True)
    c[1].metric("Flagged", f"{S['n_flagged']:,}", f"{S['flag_rate']:.1%}", delta_color="off", border=True)
    c[2].metric("Seed stability (Jaccard)", f"{S['seed_stability_jaccard']['mean']:.2f}", border=True,
                help="Overlap of flag sets across random seeds; 1 = identical.")
    c[3].metric("Flags with NDVI z ≤ −2", f"{S['low_ndvi_rule']['share_of_iforest_flags_with_z_le_-2']:.0%}",
                border=True)
    st.caption("Features: " + ", ".join(f"`{f}`" for f in S["features"]) +
               f" · contamination {S['parameters']['contamination']} · {S['parameters']['n_estimators']} trees")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Why weather is not a model feature**")
        ab = pd.DataFrame({
            "variant": ["Final (vegetation only)", "+ weather features", "Raw NDVI/NDMI only"],
            "max_rate": [S["max_month_flag_rate"][1], S["ablation_with_weather"]["max_month_flag_rate"][1],
                         S["ablation_without_z_scores"]["max_month_flag_rate"][1]],
            "month": [S["max_month_flag_rate"][0], S["ablation_with_weather"]["max_month_flag_rate"][0],
                      S["ablation_without_z_scores"]["max_month_flag_rate"][0]],
        })
        fa = px.bar(ab, x="variant", y=ab["max_rate"] * 100, text=ab["month"],
                    color="variant", color_discrete_sequence=[GREEN, RED, GREY])
        fa.update_layout(height=320, showlegend=False, margin=dict(l=10, r=10, t=10, b=10),
                         yaxis_title="Highest monthly flag rate (%)", xaxis_title=None)
        st.plotly_chart(fa, width="stretch", config={"displaylogo": False})
        st.caption("Weather comes from one point, so it is identical for every pixel in a month. Adding it made the "
                   "model flag 100 % of Nov 2021 (572 mm rain), isolating a month rather than places.")
    with c2:
        st.markdown("**Decision space** · 8,000 random modelled pixel-months")
        smp = df[df["model_eligible"]].sample(8000, random_state=0)
        fd = px.scatter(smp, x="ndvi_anomaly_z", y="ndmi_anomaly_z",
                        color=smp["flag"].map({True: "flagged", False: "normal"}),
                        color_discrete_map={"flagged": RED, "normal": "rgba(120,120,120,0.35)"},
                        hover_data={"mkey": True, "pixel_id": True}, opacity=0.8,
                        labels={"ndvi_anomaly_z": "NDVI z", "ndmi_anomaly_z": "NDMI z", "color": ""})
        fd.update_traces(marker=dict(size=5))
        fd.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.1))
        fd.update_xaxes(range=[-8, 6])
        fd.update_yaxes(range=[-8, 6])
        st.plotly_chart(fd, width="stretch", config={"displaylogo": False})

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Sensitivity to contamination and seed**")
        sens = pd.DataFrame(S["sensitivity"])
        fsn = px.bar(sens, x=sens["seed"].astype(str), y="containment_vs_default",
                     color=sens["contamination"].astype(str), barmode="group",
                     labels={"x": "seed", "containment_vs_default": "Share of smaller set inside default",
                             "color": "contamination"})
        fsn.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_range=[0, 1.05])
        st.plotly_chart(fsn, width="stretch", config={"displaylogo": False})
    with c4:
        st.markdown("**Feature distributions: flagged vs normal**")
        feat = st.selectbox("Feature", S["features"], key="feat_box", label_visibility="collapsed")
        fbx = px.box(smp, x=smp["flag"].map({True: "flagged", False: "normal"}), y=feat, points=False,
                     color=smp["flag"].map({True: "flagged", False: "normal"}),
                     color_discrete_map={"flagged": RED, "normal": GREY}, labels={"x": ""})
        fbx.update_layout(height=260, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fbx, width="stretch", config={"displaylogo": False})

# --- About -------------------------------------------------------------------
with tab_about:
    R = REPORT
    st.subheader("Data, quality checks and limitations")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
**Sources**
* **Vegetation:** DiCRA (NABARD / UNDP) monthly NDVI and NDMI composites via STAC
  `{SETTINGS.stac_url}`, ~101 m, clipped to the DiCRA {SETTINGS.district_name} district polygon (`TND0037`).
* **Weather:** NASA POWER daily point data at {SETTINGS.power_lat} N, {SETTINGS.power_lon} E
  (`PRECTOTCORR`, `T2M`, `RH2M`), aggregated to months. One ~50 km cell, so regional context only.

**Data volume**
* {R['n_pixels']:,} sampled pixels (every {R['sample_stride']}th) × {R['n_ndvi_dates']} monthly composites
  = {R['rows']:,} pixel-months.
* Months with no composite upstream: {', '.join(R.get('months_in_period_without_raster', [])) or 'none'}.
""")
    with c2:
        st.markdown(f"""
**Data-quality issues found and handled**
1. 172 of 182 GeoTIFFs lack a usable CRS; EPSG:3857 is taken from the STAC item and checked against its bbox.
2. No nodata value; missing pixels are NaN. Values are physical indices quantised to 0.01.
3. **Zero-fill artefact:** {R.get('zero_fill_masked_rows', 0)} pixel-months with NDVI = NDMI = 0
   masked (mostly Nov 2026).
4. **Weather confound:** single-point weather made the model flag whole months, so it was removed from the
   pixel-level features.

**Limitations**
* No ground truth: flags are statistical rarity, not damage.
* Monthly composites hide within-month events; cloud handling is upstream and undocumented.
* At most 7 other years per calendar month for the baseline.
* DiCRA STAC licence reads "proprietary"; catalogue page says CC-BY 4.0. To be confirmed.
""")
    st.link_button("Technical report on GitHub", f"{REPO}/blob/main/docs/technical_report.md")
