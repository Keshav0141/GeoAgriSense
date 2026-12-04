"""Step 5: build the pixel-sample x month feature table.

1. Define a sampling grid: every `SAMPLE_STRIDE`-th pixel inside the AOI on
   the first NDVI raster's grid.
2. Sample every NDVI raster at those pixel centres; sample the temporally
   nearest NDMI raster (within `NDMI_MAX_DAYS`).
3. Convert raw values to physical index values (nodata, scale/offset, valid
   range [-1, 1]).
4. Join monthly NASA POWER weather by calendar month.
5. Flag persistently non-vegetated pixels (median NDVI < threshold).
6. Compute leave-one-out same-pixel same-calendar-month NDVI z-scores.

Outputs
-------
data/processed/environmental_features.csv (+ .parquet when pyarrow is present)
data/processed/sample_points.geojson
data/processed/feature_build_report.json
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.transform import rowcol, xy

from src.config import PATHS, SETTINGS
from src.features import clean_index, leave_one_out_baseline, match_nearest_dates, monthly_weather
from src.utils import get_logger, read_json, utc_now, write_json

log = get_logger("build_features")


def ok_files(collection: str) -> pd.DataFrame:
    files = [f for f in read_json(PATHS.raw / "satellite_manifest.json")["files"]
             if f["collection"] == collection and f["status"] == "ok"]
    df = pd.DataFrame(files)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def sampling_grid(ref_path, aoi: gpd.GeoDataFrame, stride: int) -> gpd.GeoDataFrame:
    with rasterio.open(ref_path) as src:
        aoi_src = aoi.to_crs(src.crs)
        inside = geometry_mask(aoi_src.geometry, out_shape=(src.height, src.width),
                               transform=src.transform, invert=True)
        rows, cols = np.mgrid[0:src.height:stride, 0:src.width:stride]
        rows, cols = rows.ravel(), cols.ravel()
        keep = inside[rows, cols]
        rows, cols = rows[keep], cols[keep]
        xs, ys = xy(src.transform, rows, cols, offset="center")
        crs = src.crs
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = to_ll.transform(np.asarray(xs), np.asarray(ys))
    return gpd.GeoDataFrame({
        "pixel_id": [f"r{r}_c{c}" for r, c in zip(rows, cols)],
        "x": xs, "y": ys,
        "longitude": np.round(lon, 6), "latitude": np.round(lat, 6),
    }, geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326").assign(src_crs=str(crs))


def sample_raster(path, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Values at map coordinates, physical units, NaN where invalid."""
    with rasterio.open(path) as src:
        arr = src.read(1)
        r, c = rowcol(src.transform, xs, ys)
        r, c = np.asarray(r), np.asarray(c)
        inb = (r >= 0) & (r < src.height) & (c >= 0) & (c < src.width)
        raw = np.full(len(xs), np.nan)
        raw[inb] = arr[r[inb], c[inb]]
        return clean_index(raw, src.nodata, src.scales[0] or 1.0, src.offsets[0] or 0.0)


def main() -> None:
    PATHS.ensure()
    aoi = gpd.read_file(PATHS.raw / "study_area.geojson")
    ndvi_files = ok_files("ndvi")
    ndmi_files = ok_files("ndmi")
    if ndvi_files.empty:
        raise SystemExit("No NDVI rasters in manifest; run download_satellite first.")

    pts = sampling_grid(PATHS.root / ndvi_files.loc[0, "local_path"], aoi, SETTINGS.sample_stride)
    log.info("Sampling grid: %d pixel centres (stride=%d)", len(pts), SETTINGS.sample_stride)
    pts.drop(columns=["x", "y"]).to_file(PATHS.processed / "sample_points.geojson", driver="GeoJSON")
    xs, ys = pts["x"].to_numpy(), pts["y"].to_numpy()

    if not ndmi_files.empty:
        ndvi_files["ndmi_date"] = match_nearest_dates(ndvi_files["date"], ndmi_files["date"], SETTINGS.ndmi_max_days)
    else:
        ndvi_files["ndmi_date"] = pd.NaT
    ndmi_lookup = dict(zip(ndmi_files.get("date", []), ndmi_files.get("local_path", [])))

    frames = []
    for _, f in ndvi_files.iterrows():
        ndvi = sample_raster(PATHS.root / f["local_path"], xs, ys)
        if pd.notna(f["ndmi_date"]):
            ndmi = sample_raster(PATHS.root / ndmi_lookup[f["ndmi_date"]], xs, ys)
        else:
            ndmi = np.full(len(xs), np.nan)
        frames.append(pd.DataFrame({
            "date": f["date"], "pixel_id": pts["pixel_id"].values,
            "longitude": pts["longitude"].values, "latitude": pts["latitude"].values,
            "ndvi": ndvi, "ndmi": ndmi, "ndmi_date": f["ndmi_date"], "ndvi_item_id": f["item_id"],
        }))
    df = pd.concat(frames, ignore_index=True)
    n_raw = len(df)

    # Zero-fill artefact: DiCRA values are quantised to 0.01, so a single
    # exact 0 can be genuine, but NDVI == 0 AND NDMI == 0 at the same pixel is
    # the signature of gap filling (seen in 17.6 % of the Nov 2026 composite
    # vs a 0.04 % median elsewhere). Treat those pixels as nodata.
    zero_fill = (df["ndvi"] == 0) & (df["ndmi"] == 0)
    zero_fill_by_date = df.loc[zero_fill].groupby(df["date"].dt.strftime("%Y-%m")).size()
    df.loc[zero_fill, ["ndvi", "ndmi"]] = np.nan
    if zero_fill.any():
        log.info("Masked %d zero-filled pixel-months (top: %s)", int(zero_fill.sum()),
                 zero_fill_by_date.sort_values(ascending=False).head(3).to_dict())

    # DiCRA items are monthly composites stamped on the last day of the month.
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    df["cal_month"] = df["date"].dt.month

    daily = pd.read_csv(PATHS.raw / "thanjavur_weather_daily.csv", parse_dates=["date"])
    wx = monthly_weather(daily)
    df = df.merge(wx, on="month", how="left")

    pix_median = df.groupby("pixel_id")["ndvi"].median()
    df["pixel_median_ndvi"] = df["pixel_id"].map(pix_median)
    df["vegetated"] = df["pixel_median_ndvi"] >= SETTINGS.min_pixel_median_ndvi

    base = leave_one_out_baseline(df, "ndvi", min_n=SETTINGS.min_baseline_years)
    base_ndmi = leave_one_out_baseline(df, "ndmi", min_n=SETTINGS.min_baseline_years)[["ndmi_anomaly_z"]]
    df = pd.concat([df, base, base_ndmi], axis=1)

    df = df.drop(columns=["cal_month"]).sort_values(["date", "pixel_id"]).reset_index(drop=True)
    out_csv = PATHS.processed / "environmental_features.csv"
    df.to_csv(out_csv, index=False)
    try:
        df.to_parquet(PATHS.processed / "environmental_features.parquet", index=False)
    except Exception:  # noqa: BLE001 - parquet is an optional speed-up
        pass

    report = {
        "built_at": utc_now(),
        "n_pixels": int(len(pts)),
        "n_ndvi_dates": int(ndvi_files.shape[0]),
        "n_ndmi_dates": int(ndmi_files.shape[0]),
        "ndvi_dates_without_ndmi": [str(d.date()) for d in ndvi_files.loc[ndvi_files["ndmi_date"].isna(), "date"]],
        "rows": n_raw,
        "missing_fraction": df[["ndvi", "ndmi", "rainfall_mm", "temperature_c", "relative_humidity_pct",
                                "ndvi_anomaly_z", "ndmi_anomaly_z"]].isna().mean().round(4).to_dict(),
        "months_in_period_without_raster": sorted(
            set(pd.period_range(SETTINGS.start_date, SETTINGS.end_date, freq="M").strftime("%Y-%m"))
            - set(ndvi_files["date"].dt.strftime("%Y-%m"))),
        "zero_fill_masked_rows": int(zero_fill.sum()),
        "zero_fill_masked_by_month": {k: int(v) for k, v in zero_fill_by_date.items()},
        "non_vegetated_pixels": int((~pix_median.ge(SETTINGS.min_pixel_median_ndvi)).sum()),
        "min_pixel_median_ndvi": SETTINGS.min_pixel_median_ndvi,
        "sample_stride": SETTINGS.sample_stride,
        "ndmi_max_days": SETTINGS.ndmi_max_days,
        "min_baseline_years": SETTINGS.min_baseline_years,
        "weather_months_incomplete": wx.loc[wx["rainfall_mm"].isna(), "month"].dt.strftime("%Y-%m").tolist(),
    }
    write_json(PATHS.processed / "feature_build_report.json", report)
    log.info("Feature table: %d rows x %d cols -> %s", len(df), df.shape[1], out_csv.name)
    log.info("Missing fractions: %s", report["missing_fraction"])


if __name__ == "__main__":
    main()
