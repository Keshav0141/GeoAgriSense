"""Step 7: static figures and an interactive HTML map from executed outputs.

Every figure is generated from files the pipeline produced; nothing is
hand-entered.

Outputs (results/figures/)
-------
01_ndvi_map_latest.png         latest NDVI raster clipped to the district
02_ndvi_rainfall_timeseries.png district-mean NDVI/NDMI vs monthly rainfall
03_seasonal_cycle.png          calendar-month climatology of NDVI and rainfall
04_ndvi_anomaly_map_<month>.png NDVI z-score map for the month with most flags
05_flag_rate_by_month.png      share of modelled samples flagged, per month
06_flagged_vs_normal.png       feature distributions, flagged vs not
anomaly_map.html               Folium map of flagged samples (most-flagged month)
data/processed/monthly_summary.csv
"""
from __future__ import annotations

import json

import folium
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from rasterio.plot import plotting_extent  # noqa: E402

from src.config import PATHS, SETTINGS  # noqa: E402
from src.utils import get_logger, read_json  # noqa: E402

log = get_logger("make_figures")
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 9})
GREEN, BLUE, GREY, RED = "#2f7d3a", "#2b6cb0", "#8a8a8a", "#c0392b"


def load_results() -> pd.DataFrame:
    pq = PATHS.processed / "anomaly_results.parquet"
    if pq.exists():
        return pd.read_parquet(pq)
    return pd.read_csv(PATHS.processed / "anomaly_results.csv", parse_dates=["date", "month"])


def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    veg = df[df["vegetated"].astype(bool)]
    g = veg.groupby("month")
    out = pd.DataFrame({
        "ndvi_mean": g["ndvi"].mean(),
        "ndvi_p10": g["ndvi"].quantile(0.10),
        "ndvi_p90": g["ndvi"].quantile(0.90),
        "ndmi_mean": g["ndmi"].mean(),
        "ndvi_valid_fraction": g["ndvi"].apply(lambda s: s.notna().mean()),
        "mean_ndvi_z": g["ndvi_anomaly_z"].mean(),
        "rainfall_mm": g["rainfall_mm"].first(),
        "temperature_c": g["temperature_c"].first(),
        "relative_humidity_pct": g["relative_humidity_pct"].first(),
        "n_modelled": g["model_eligible"].sum(),
        "n_flagged": g["anomaly"].apply(lambda s: int((s == -1).sum())),
        "n_low_ndvi_rule": g["low_ndvi_rule"].sum(),
    }).reset_index()
    out["flag_rate"] = out["n_flagged"] / out["n_modelled"].replace(0, np.nan)
    return out


def fig_latest_map(aoi: gpd.GeoDataFrame) -> str | None:
    files = sorted((PATHS.rasters / "ndvi").glob("*.tif"))
    if not files:
        return None
    path = files[-1]
    with rasterio.open(path) as src:
        arr = src.read(1, masked=True).astype(float).filled(np.nan)
        arr[(arr < -1) | (arr > 1)] = np.nan
        ext = plotting_extent(src)
        aoi_src = aoi.to_crs(src.crs)
    ndmi_path = PATHS.rasters / "ndmi" / path.name
    n_fill = 0
    if ndmi_path.exists():  # same zero-fill mask as build_features
        with rasterio.open(ndmi_path) as s2:
            ndmi = s2.read(1).astype(float)
        fill = (arr == 0) & (ndmi == 0)
        n_fill = int(fill.sum())
        arr[fill] = np.nan
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    im = ax.imshow(arr, extent=ext, cmap="RdYlGn", vmin=-0.2, vmax=0.9, interpolation="nearest")
    aoi_src.boundary.plot(ax=ax, color="black", linewidth=0.8)
    ax.set_title(f"{SETTINGS.district_name} NDVI, monthly composite {path.stem}")
    ax.set_axis_off()
    cb = fig.colorbar(im, ax=ax, shrink=0.7)
    cb.set_label("NDVI")
    valid = np.isfinite(arr).sum() + n_fill
    note = (f"Source: DiCRA (NABARD/UNDP) NDVI, STAC item tamilnadu_ndvi_{path.stem.replace('-', '')}.\n"
            "White = no data" + (f", incl. {100 * n_fill / max(valid, 1):.1f}% zero-filled pixels masked."
                                 if n_fill else "."))
    fig.text(0.02, 0.01, note, fontsize=7, color=GREY, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(PATHS.figures / "01_ndvi_map_latest.png", bbox_inches="tight")
    plt.close(fig)
    return path.stem


def fig_timeseries(ms: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax2 = ax.twinx()
    ax2.bar(ms["month"], ms["rainfall_mm"], width=25, color=BLUE, alpha=0.25, label="Rainfall (mm/month)")
    ax.fill_between(ms["month"], ms["ndvi_p10"], ms["ndvi_p90"], color=GREEN, alpha=0.15, label="NDVI P10-P90")
    ax.plot(ms["month"], ms["ndvi_mean"], color=GREEN, lw=1.6, label="NDVI mean")
    ax.plot(ms["month"], ms["ndmi_mean"], color="#8e6c1f", lw=1.2, ls="--", label="NDMI mean")
    ax.set_ylabel("Index value")
    ax2.set_ylabel("Rainfall (mm/month)", color=BLUE)
    ax2.spines["right"].set_visible(True)
    ax.set_title(f"{SETTINGS.district_name}: vegetated-pixel NDVI/NDMI vs NASA POWER rainfall")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=4, frameon=False, fontsize=8)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    fig.tight_layout()
    fig.savefig(PATHS.figures / "02_ndvi_rainfall_timeseries.png")
    plt.close(fig)


def fig_seasonal(ms: pd.DataFrame) -> None:
    c = ms.assign(m=ms["month"].dt.month).groupby("m")[["ndvi_mean", "ndmi_mean", "rainfall_mm"]].mean()
    labels = list("JFMAMJJASOND")
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax2 = ax.twinx()
    ax2.bar(c.index, c["rainfall_mm"], color=BLUE, alpha=0.25)
    ax.plot(c.index, c["ndvi_mean"], color=GREEN, marker="o", lw=1.6, label="NDVI")
    ax.plot(c.index, c["ndmi_mean"], color="#8e6c1f", marker="s", lw=1.2, ls="--", label="NDMI")
    ax.set_xticks(range(1, 13), labels)
    ax.set_ylabel("Mean index value")
    ax2.set_ylabel("Mean rainfall (mm/month)", color=BLUE)
    ax2.spines["right"].set_visible(True)
    ax.set_title("Seasonal cycle (mean by calendar month)")
    ax.legend(frameon=False, loc="upper left")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    fig.tight_layout()
    fig.savefig(PATHS.figures / "03_seasonal_cycle.png")
    plt.close(fig)


def fig_anomaly_map(df: pd.DataFrame, aoi: gpd.GeoDataFrame, month: pd.Timestamp) -> None:
    d = df[(df["month"] == month) & df["vegetated"].astype(bool)]
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    aoi.boundary.plot(ax=ax, color="black", linewidth=0.8)
    sc = ax.scatter(d["longitude"], d["latitude"], c=d["ndvi_anomaly_z"], cmap="RdBu", vmin=-3, vmax=3, s=6)
    fl = d[d["anomaly"] == -1]
    ax.scatter(fl["longitude"], fl["latitude"], facecolors="none", edgecolors="black", s=22, lw=0.7,
               label=f"Isolation Forest flag (n={len(fl)})")
    ax.set_title(f"NDVI anomaly (z vs same month, other years): {month:%Y-%m}")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    cb = fig.colorbar(sc, ax=ax, shrink=0.7)
    cb.set_label("NDVI z-score")
    fig.tight_layout()
    fig.savefig(PATHS.figures / f"04_ndvi_anomaly_map_{month:%Y-%m}.png")
    plt.close(fig)


def fig_flag_rate(ms: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.bar(ms["month"], 100 * ms["flag_rate"], width=25, color=RED, alpha=0.75)
    ax.axhline(100 * SETTINGS.contamination, color=GREY, ls=":", lw=1, label="Overall contamination setting")
    ax.set_ylabel("% of modelled samples flagged")
    ax.set_title("Isolation Forest flags by month")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PATHS.figures / "05_flag_rate_by_month.png")
    plt.close(fig)


def fig_flagged_vs_normal(df: pd.DataFrame, feats: list[str]) -> None:
    d = df[df["model_eligible"].astype(bool)]
    n = len(feats)
    fig, axes = plt.subplots(1, n, figsize=(2.0 * n, 3.2))
    for ax, f in zip(np.atleast_1d(axes), feats):
        data = [d.loc[d["anomaly"] == 1, f].dropna(), d.loc[d["anomaly"] == -1, f].dropna()]
        ax.boxplot(data, widths=0.6, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "#e8e8e8"}, medianprops={"color": "black"})
        ax.set_xticks([1, 2], ["normal", "flagged"])
        ax.set_title(f, fontsize=8)
    fig.suptitle("Feature distributions: flagged vs normal (outliers hidden)", fontweight="bold", fontsize=9)
    fig.tight_layout()
    fig.savefig(PATHS.figures / "06_flagged_vs_normal.png")
    plt.close(fig)


def folium_map(df: pd.DataFrame, aoi: gpd.GeoDataFrame, month: pd.Timestamp) -> None:
    d = df[(df["month"] == month) & df["vegetated"].astype(bool)].dropna(subset=["ndvi"])
    c = aoi.to_crs(4326).union_all().centroid
    m = folium.Map(location=[c.y, c.x], zoom_start=9, tiles="OpenStreetMap")
    folium.GeoJson(json.loads(aoi[["geometry"]].to_crs(4326).to_json()), name="District boundary",
                   style_function=lambda _: {"color": "#333", "weight": 1.5, "fillOpacity": 0}).add_to(m)
    flags = folium.FeatureGroup(name=f"Flagged samples {month:%Y-%m}")
    for _, r in d[d["anomaly"] == -1].iterrows():
        folium.CircleMarker(
            [r.latitude, r.longitude], radius=4, color=RED, fill=True, fill_opacity=0.8,
            popup=(f"pixel {r.pixel_id}<br>NDVI {r.ndvi:.3f} (z {r.ndvi_anomaly_z:.2f})<br>"
                   f"NDMI {r.ndmi:.3f}<br>score {r.anomaly_score:.3f}"),
        ).add_to(flags)
    flags.add_to(m)
    folium.LayerControl().add_to(m)
    m.save(PATHS.figures / "anomaly_map.html")


def main() -> None:
    PATHS.ensure()
    df = load_results()
    for c in ("date", "month"):
        df[c] = pd.to_datetime(df[c])
    aoi = gpd.read_file(PATHS.raw / "study_area.geojson")
    ms = monthly_summary(df)
    ms.to_csv(PATHS.processed / "monthly_summary.csv", index=False)

    latest = fig_latest_map(aoi)
    fig_timeseries(ms)
    fig_seasonal(ms)
    fig_flag_rate(ms)
    top_month = ms.loc[ms["n_flagged"].idxmax(), "month"]
    fig_anomaly_map(df, aoi, top_month)
    feats = read_json(PATHS.processed / "model_summary.json")["features"]
    fig_flagged_vs_normal(df, feats)
    folium_map(df, aoi, top_month)
    log.info("Figures written to %s (latest NDVI map: %s; most-flagged month: %s)",
             PATHS.figures.relative_to(PATHS.root), latest, f"{top_month:%Y-%m}")


if __name__ == "__main__":
    main()
