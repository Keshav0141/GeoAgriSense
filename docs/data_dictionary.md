# GeoAgriSense Data Dictionary

Applies to `data/processed/environmental_features.csv` and `anomaly_results.csv`. One row is one sampled pixel in one monthly composite.

## Identity, time and location

| Field | Meaning | Unit / representation | Notes |
|---|---|---|---|
| `date` | DiCRA composite date | YYYY-MM-DD | STAC item `datetime`. DiCRA stamps monthly composites on the **last day of the month**. |
| `month` | Calendar-month key | Timestamp, first of month | Join key for weather. |
| `pixel_id` | Sampled pixel | `r{row}_c{col}` | Row/column on the clipped NDVI grid (EPSG:3857, ~101.19 m). Stable across dates. |
| `longitude`, `latitude` | Pixel centre | Decimal degrees, WGS84 | Transformed from EPSG:3857. |
| `ndvi_item_id` | Source STAC item | string | e.g. `tamilnadu_ndvi_20261130`. |
| `ndmi_date` | Date of the NDMI composite used | YYYY-MM-DD | Nearest within `NDMI_MAX_DAYS` (45). Same month in every case so far. |

## Satellite indices

| Field | Meaning | Unit | Notes |
|---|---|---|---|
| `ndvi` | DiCRA NDVI | unitless, −1 to 1 | Physical value, quantised to 0.01, no scale factor. NaN = no data. Joint NDVI = NDMI = 0 masked as gap fill. |
| `ndmi` | DiCRA NDMI | unitless, −1 to 1 | Same handling as NDVI. |
| `pixel_median_ndvi` | Median NDVI of this pixel over the period | unitless | Used to exclude persistently non-vegetated pixels. |
| `vegetated` | `pixel_median_ndvi ≥ MIN_PIXEL_MEDIAN_NDVI` (0.15) | bool | Non-vegetated pixels are not modelled. |

## Baseline and anomalies

| Field | Meaning | Unit | Notes |
|---|---|---|---|
| `ndvi_baseline_mean` | Mean NDVI of the same pixel and calendar month in **other** years | NDVI | Leave-one-out. NaN if fewer than `MIN_BASELINE_YEARS` (3) other values. |
| `ndvi_baseline_std` | Sample standard deviation of those values | NDVI | NaN if zero spread. |
| `ndvi_baseline_n` | Number of other-year values available | count | |
| `ndvi_anomaly_z` | `(ndvi − ndvi_baseline_mean) / ndvi_baseline_std` | standard deviations | Not a crop-damage label. |
| `ndmi_anomaly_z` | Same, for NDMI | standard deviations | |

## Weather (NASA POWER, one point at 10.787 N, 79.137 E)

| Field | Meaning | Unit | Notes |
|---|---|---|---|
| `rainfall_mm` | Monthly sum of `PRECTOTCORR` | mm/month | API reports mm/day. NaN if fewer than 25 valid days. |
| `temperature_c` | Monthly mean `T2M` | °C | |
| `relative_humidity_pct` | Monthly mean `RH2M` | % | |
| `rainfall_anomaly_mm` | Rainfall minus the mean for that calendar month over 2019–2026 | mm/month | |
| `weather_days` | Valid daily values in the month | count | |

Weather values are the same for every pixel in a month. They are regional context and are **not** used as pixel-level model features.

## Model outputs (`anomaly_results.csv` only)

| Field | Meaning | Unit | Notes |
|---|---|---|---|
| `model_eligible` | Vegetated pixel with all model features present | bool | |
| `anomaly` | Isolation Forest label | 1 normal, −1 flagged, NaN not modelled | |
| `anomaly_score` | `decision_function` value | model-relative | Lower is more unusual; negative values are flagged. |
| `low_ndvi_rule` | `ndvi_anomaly_z ≤ −2` on a vegetated pixel | bool | A transparent baseline to compare the model against. |

## Field-sample integration output (`integrate_field_samples`)

Input columns are passed through unchanged. Added columns:

| Field | Meaning |
|---|---|
| `inside_study_area` | Point falls inside the district polygon |
| `ndvi_composite`, `ndmi_composite` | Composite dates used (same month as `collected_at`, else nearest within 45 days) |
| `ndvi`, `ndmi` | Values at the exact sample location |
| `ndvi_baseline_mean/std/n`, `ndvi_anomaly_z` | Same-location, same-month baseline from other years |
| `rainfall_mm`, `temperature_c`, `relative_humidity_pct`, `rainfall_anomaly_mm` | Monthly weather for the collection month |
| `qa` | `ok`, or the reasons context is missing |

Always keep source metadata, and check scale factors, units, nodata and quality flags against `data/raw/satellite_manifest.json` before interpreting raster values.
