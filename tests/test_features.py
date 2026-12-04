"""Unit tests for feature engineering and field-sample integration.

All data here are synthetic test fixtures, never pipeline outputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from src.features import clean_index, leave_one_out_baseline, match_nearest_dates, monthly_weather
from src.integrate_field_samples import attach_context, validate


def test_monthly_weather_sums_rain_and_masks_partial_months():
    days = pd.date_range("2020-01-01", "2020-02-10", freq="D")
    daily = pd.DataFrame({"date": days, "PRECTOTCORR": 1.0, "T2M": 25.0, "RH2M": 70.0})
    out = monthly_weather(daily, min_days=25).set_index("month")
    assert out.loc["2020-01-01", "rainfall_mm"] == pytest.approx(31.0)
    assert out.loc["2020-01-01", "temperature_c"] == pytest.approx(25.0)
    assert np.isnan(out.loc["2020-02-01", "rainfall_mm"])  # only 10 days


def test_leave_one_out_excludes_self():
    vals = [0.5, 0.6, 0.7, 0.2]  # four Januaries for one pixel
    df = pd.DataFrame({"pixel_id": "p", "cal_month": 1, "ndvi": vals})
    out = leave_one_out_baseline(df, min_n=3)
    others = np.array([0.5, 0.6, 0.7])
    assert out.loc[3, "ndvi_baseline_mean"] == pytest.approx(others.mean())
    assert out.loc[3, "ndvi_baseline_std"] == pytest.approx(others.std(ddof=1))
    assert out.loc[3, "ndvi_anomaly_z"] == pytest.approx((0.2 - others.mean()) / others.std(ddof=1))


def test_leave_one_out_requires_min_history_and_handles_nan():
    df = pd.DataFrame({"pixel_id": "p", "cal_month": 1, "ndvi": [0.5, np.nan, 0.6]})
    out = leave_one_out_baseline(df, min_n=3)
    assert out["ndvi_anomaly_z"].isna().all()
    assert out.loc[1, "ndvi_baseline_n"] is pd.NA


def test_match_nearest_dates_respects_tolerance():
    t = pd.Series(pd.to_datetime(["2020-01-31", "2020-03-31"]))
    c = pd.Series(pd.to_datetime(["2020-02-05", "2020-07-31"]))
    m = match_nearest_dates(t, c, max_days=10)
    assert m.iloc[0] == pd.Timestamp("2020-02-05")
    assert pd.isna(m.iloc[1])


def test_clean_index_nodata_scale_range():
    raw = np.array([-9999, 5000, 12000], dtype="int32")
    v = clean_index(raw, nodata=-9999, scale=1e-4)
    assert np.isnan(v[0]) and v[1] == pytest.approx(0.5) and np.isnan(v[2])


def test_validate_flags_bad_records():
    s = pd.DataFrame({"sample_id": ["a", "a", "b"], "latitude": [10.7, 10.7, 200],
                      "longitude": [79.1, 79.1, 79.1], "collected_at": ["2024-01-05", "2024-01-05", "nope"]})
    q = validate(s)["qa"].tolist()
    assert "duplicate sample_id" in q[0] and "bad latitude" in q[2] and "bad timestamp" in q[2]


def _write_raster(path, value, nodata=-9999.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((10, 10), value, dtype="float32")
    arr[0, 0] = nodata
    with rasterio.open(path, "w", driver="GTiff", height=10, width=10, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(79.0, 11.0, 0.01, 0.01), nodata=nodata) as dst:
        dst.write(arr, 1)


def test_attach_context_end_to_end(tmp_path):
    rd = tmp_path / "rasters"
    for year, v in zip(range(2020, 2025), [0.60, 0.62, 0.58, 0.61, 0.30]):
        _write_raster(rd / "ndvi" / f"{year}-01-31.tif", v)
        _write_raster(rd / "ndmi" / f"{year}-01-31.tif", v / 2)
    samples = pd.DataFrame({
        "sample_id": ["in", "nodata", "out"],
        "latitude": [10.955, 10.995, 5.0],
        "longitude": [79.055, 79.005, 79.0],
        "collected_at": ["2024-01-15", "2024-01-15", "2024-01-15"],
    })
    out = attach_context(samples, raster_dir=rd, weather_csv=tmp_path / "none.csv",
                         aoi_path=tmp_path / "none.geojson", min_baseline=3).set_index("sample_id")
    assert out.loc["in", "ndvi"] == pytest.approx(0.30, abs=1e-6)
    assert out.loc["in", "ndmi"] == pytest.approx(0.15, abs=1e-6)
    assert out.loc["in", "ndvi_baseline_n"] == 4
    assert out.loc["in", "ndvi_anomaly_z"] < -10
    assert out.loc["in", "qa"] == "ok"
    assert np.isnan(out.loc["nodata", "ndvi"]) and "nodata" in out.loc["nodata", "qa"]
    assert np.isnan(out.loc["out", "ndvi"])
