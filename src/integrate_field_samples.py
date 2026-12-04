"""Attach environmental context to on-site diagnostic test records.

This is the bridge to a field-testing workflow: given a CSV of test records
(sample ID, GPS, timestamp, result), it adds, for each record,

* NDVI and NDMI at the exact sample location from the monthly composite
  covering the collection date (or the nearest within `NDMI_MAX_DAYS`);
* the same-location, same-calendar-month NDVI baseline from other years
  and the resulting z-score;
* monthly NASA POWER rainfall, temperature and humidity;
* a QA column explaining any missing context (outside AOI, no raster, ...).

No diagnostic data ship with this repository. Use
`data/templates/field_samples_template.csv` as the input schema.

Usage
-----
    python -m src.integrate_field_samples path/to/samples.csv [-o out.csv]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.transform import rowcol

from src.config import PATHS, SETTINGS
from src.features import clean_index, monthly_weather
from src.utils import get_logger, read_json

log = get_logger("integrate_field_samples")

REQUIRED = ["sample_id", "latitude", "longitude", "collected_at"]


def validate(samples: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in samples.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    s = samples.copy()
    s["collected_at"] = pd.to_datetime(s["collected_at"], errors="coerce", utc=True).dt.tz_convert(None)
    s["latitude"] = pd.to_numeric(s["latitude"], errors="coerce")
    s["longitude"] = pd.to_numeric(s["longitude"], errors="coerce")
    issues = []
    for _, r in s.iterrows():
        msg = []
        if pd.isna(r["collected_at"]):
            msg.append("bad timestamp")
        if pd.isna(r["latitude"]) or not -90 <= r["latitude"] <= 90:
            msg.append("bad latitude")
        if pd.isna(r["longitude"]) or not -180 <= r["longitude"] <= 180:
            msg.append("bad longitude")
        issues.append("; ".join(msg))
    s["qa"] = issues
    dup = s["sample_id"].duplicated(keep=False)
    s.loc[dup, "qa"] = s.loc[dup, "qa"].where(s.loc[dup, "qa"] == "", s.loc[dup, "qa"] + "; ") + "duplicate sample_id"
    return s


def raster_table(collection: str, raster_dir: Path) -> pd.DataFrame:
    files = sorted((raster_dir / collection).glob("*.tif"))
    return pd.DataFrame({"date": pd.to_datetime([f.stem for f in files]), "path": files})


def sample_points(path: Path, lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    with rasterio.open(path) as src:
        tf = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        xs, ys = tf.transform(lons, lats)
        r, c = rowcol(src.transform, xs, ys)
        r, c = np.asarray(r), np.asarray(c)
        inb = (r >= 0) & (r < src.height) & (c >= 0) & (c < src.width)
        raw = np.full(len(lons), np.nan)
        if inb.any():
            raw[inb] = src.read(1)[r[inb], c[inb]]
        return clean_index(raw, src.nodata, src.scales[0] or 1.0, src.offsets[0] or 0.0)


def composite_for(dates: pd.Series, table: pd.DataFrame, max_days: int) -> pd.Series:
    """Map each collection date to the monthly composite of the same month,
    else the nearest composite within max_days."""
    if table.empty:
        return pd.Series(pd.NaT, index=dates.index)
    by_month = dict(zip(table["date"].dt.to_period("M"), table["date"]))
    out = []
    for d in dates:
        if pd.isna(d):
            out.append(pd.NaT)
            continue
        same = by_month.get(d.to_period("M"))
        if same is not None:
            out.append(same)
            continue
        delta = (table["date"] - d).abs()
        i = delta.idxmin()
        out.append(table.loc[i, "date"] if delta[i] <= pd.Timedelta(days=max_days) else pd.NaT)
    return pd.Series(out, index=dates.index)


def attach_context(samples: pd.DataFrame, raster_dir: Path = PATHS.rasters,
                   weather_csv: Path = PATHS.raw / "thanjavur_weather_daily.csv",
                   aoi_path: Path = PATHS.raw / "study_area.geojson",
                   max_days: int = SETTINGS.ndmi_max_days,
                   min_baseline: int = SETTINGS.min_baseline_years) -> pd.DataFrame:
    s = validate(samples)
    good = s["qa"] == ""

    if aoi_path.exists():
        aoi = gpd.read_file(aoi_path).to_crs(4326).union_all()
        pts = gpd.points_from_xy(s["longitude"].fillna(0), s["latitude"].fillna(0))
        s["inside_study_area"] = [aoi.contains(p) for p in pts]
    else:
        s["inside_study_area"] = np.nan

    lons, lats = s["longitude"].fillna(0).to_numpy(), s["latitude"].fillna(0).to_numpy()
    for col in ("ndvi", "ndmi"):
        tbl = raster_table(col, raster_dir)
        s[f"{col}_composite"] = composite_for(s["collected_at"], tbl, max_days)
        s[col] = np.nan
        for comp, idx in s[good].groupby(f"{col}_composite").groups.items():
            path = tbl.loc[tbl["date"] == comp, "path"].iloc[0]
            s.loc[idx, col] = sample_points(path, lons[s.index.get_indexer(idx)], lats[s.index.get_indexer(idx)])

        if col == "ndvi" and not tbl.empty:
            # Same-location history for the baseline: sample every composite.
            hist = np.column_stack([sample_points(p, lons, lats) for p in tbl["path"]])
            months = tbl["date"].dt.month.to_numpy()
            means, stds, ns = [], [], []
            for i, (_, r) in enumerate(s.iterrows()):
                if pd.isna(r["ndvi_composite"]):
                    means.append(np.nan), stds.append(np.nan), ns.append(0)
                    continue
                same = (months == r["ndvi_composite"].month) & (tbl["date"] != r["ndvi_composite"]).to_numpy()
                v = hist[i, same]
                v = v[np.isfinite(v)]
                ns.append(len(v))
                means.append(v.mean() if len(v) else np.nan)
                stds.append(v.std(ddof=1) if len(v) > 1 else np.nan)
            s["ndvi_baseline_mean"] = means
            s["ndvi_baseline_std"] = stds
            s["ndvi_baseline_n"] = ns
            ok = (s["ndvi_baseline_n"] >= min_baseline) & (s["ndvi_baseline_std"] > 0)
            s["ndvi_anomaly_z"] = ((s["ndvi"] - s["ndvi_baseline_mean"]) / s["ndvi_baseline_std"]).where(ok)

    # Same zero-fill rule as build_features: NDVI == 0 and NDMI == 0 together is a gap fill.
    zero_fill = (s["ndvi"] == 0) & (s["ndmi"] == 0)
    s.loc[zero_fill, ["ndvi", "ndmi", "ndvi_anomaly_z"]] = np.nan

    if weather_csv.exists():
        wx = monthly_weather(pd.read_csv(weather_csv, parse_dates=["date"]))
        s["month"] = s["collected_at"].dt.to_period("M").dt.to_timestamp()
        s = s.merge(wx.drop(columns=["weather_days"]), on="month", how="left")

    def why(r) -> str:
        if r["qa"]:
            return r["qa"]
        reasons = []
        if r.get("inside_study_area") is False:
            reasons.append("outside study area")
        if pd.isna(r.get("ndvi_composite")):
            reasons.append("no NDVI composite within tolerance")
        elif pd.isna(r.get("ndvi")):
            reasons.append("NDVI nodata at location")
        return "; ".join(reasons) or "ok"

    s["qa"] = s.apply(why, axis=1)
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("samples_csv", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=PATHS.processed / "field_samples_with_context.csv")
    a = ap.parse_args()
    samples = pd.read_csv(a.samples_csv)
    if samples.empty:
        raise SystemExit("Input CSV has no rows.")
    out = attach_context(samples)
    out.to_csv(a.output, index=False)
    log.info("Wrote %d records -> %s; QA: %s", len(out), a.output, out["qa"].value_counts().to_dict())
    if (PATHS.raw / "satellite_manifest.json").exists():
        n = len(read_json(PATHS.raw / "satellite_manifest.json")["files"])
        log.info("Context drawn from %d cached rasters", n)


if __name__ == "__main__":
    main()
