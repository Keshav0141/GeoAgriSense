# GeoAgriSense

**Satellite and weather context for agricultural and environmental monitoring: Thanjavur, Tamil Nadu**

[![Open the live dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://geoagrisensegit-hp3ejkj7wbkw4kb33wmpxj.streamlit.app/)

**Live dashboard:** https://geoagrisensegit-hp3ejkj7wbkw4kb33wmpxj.streamlit.app/ (free hosting, so it may take ~30 s to wake up)

GeoAgriSense is an open-data pipeline. It pulls monthly NDVI and NDMI composites from the DiCRA STAC catalogue (NABARD / UNDP) and daily NASA POWER weather. It clips them to the official DiCRA Thanjavur district polygon, builds a pixel × month feature table and flags unusual vegetation behaviour with Isolation Forest. Results appear in static figures and a Streamlit dashboard. A separate module attaches the same environmental context to field diagnostic records (sample ID, GPS, timestamp, result).

> **Scientific scope.** This is exploratory anomaly detection. It does not diagnose crop disease, show contamination, predict yield or establish causation. Flags have no ground truth.

![NDVI, Nov 2026](results/figures/01_ndvi_map_latest.png)

## Status (executed 4 Dec 2026)

The full pipeline has been run on live data. All numbers below come from `data/processed/*.json` and can be reproduced with `python run_pipeline.py`.

| Item | Value |
|---|---|
| Study area | DiCRA district polygon `TND0037` (Thanjavur), 3,425.7 km² |
| Period | Jan 2019 – Nov 2026, 91 monthly composites (4 months missing upstream) |
| Rasters clipped | 182 (NDVI + NDMI), 0 failures |
| Pixel samples | 3,493 pixel centres (every 10th of ~101 m pixels ≈ 1 km spacing) |
| Feature rows | 317,863 pixel-months; 269,651 modelled |
| Isolation Forest flags | 5,393 (2.0 %, set by `contamination`) |
| Seed stability (Jaccard, 3 seeds) | 0.83 mean |
| Unit tests | 7 passing (`pytest`) |

### Problems found in the data and how they're handled

These came up while running the pipeline on real data. Each is handled in code and recorded in the outputs.

1. **Missing CRS in the GeoTIFFs.** 172 of 182 DiCRA COGs carry only a `LOCAL_CS["WGS 84 / Pseudo-Mercator"]` with no EPSG code, which PROJ cannot transform. The STAC item gives `proj:epsg: 3857`, and with that CRS the raster bounds match the item bbox exactly. The pipeline uses the STAC value and records `crs_overridden_from_stac` per file.
2. **No nodata value.** The rasters are float32 with `nodata=None`; missing pixels are NaN. Values are already physical NDVI/NDMI, quantised to 0.01, with no scale factor.
3. **Zero-fill artefact.** In the Nov 2026 composite, 17.6 % of pixels are *exactly 0 in both NDVI and NDMI*, against a 0.04 % median in other months. A pixel at exactly 0 in both indices is treated as a gap fill and masked (644 pixel-months: 623 in Nov 2026). Before masking, these produced ~580 spurious flags and roughly doubled the apparent Nov 2026 NDVI deficit.
4. **Weather confound.** NASA POWER is one point, so weather is identical for every pixel in a month. With weather in the feature set, Isolation Forest flagged **100 % of pixels in Nov 2021** (572 mm rain), which means it was isolating months, not places. Weather is therefore not a pixel-level model feature. It is analysed at month level, and the weather variant is re-run as a documented ablation.
5. **Licence mismatch.** The DiCRA data-catalogue page states CC-BY 4.0, but the STAC `ndvi`/`ndmi` collections report `"license": "proprietary"`. Confirm with DiCRA before publishing derived maps.

## Architecture

```mermaid
flowchart TD
    A[DiCRA STAC: monthly NDVI / NDMI COGs] --> D1[discover_dicra]
    A --> B1[download_boundary: DiCRA district polygon]
    C[NASA POWER daily point API] --> W[download_weather]
    D1 --> S[download_satellite: windowed COG reads, CRS fix, polygon mask]
    B1 --> S
    S --> F[build_features: pixel grid, zero-fill mask, leave-one-out z-scores]
    W --> F
    F --> M[detect_anomalies: Isolation Forest + sensitivity + ablations]
    M --> G[make_figures + monthly_summary.csv]
    M --> H[Streamlit dashboard]
    S --> I[integrate_field_samples: context for diagnostic records]
    W --> I
```

## Setup

Windows with plain Python 3.11:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

With Anaconda: `conda create -n geoagrisense python=3.11 -y && conda activate geoagrisense`, then the same `pip install`.

## Run

```powershell
python run_pipeline.py                       # all steps, about 6 min on a home connection
python run_pipeline.py --from build_features # reuse downloaded rasters
python run_pipeline.py --only make_figures
pytest -q                                    # unit tests
streamlit run dashboard/app.py               # dashboard
```

Downloads are cached: `download_satellite` skips rasters already in the manifest.

### Dashboard

* **Map explorer:** WebGL map of every sampled pixel (NDVI/NDMI or their z-scores, or the anomaly score) on light, street, dark or satellite basemaps. Click a pixel for its 8-year history against its usual range, or box/lasso a region to compare it with the district. Click a row in the flagged table to inspect that pixel.
* **Trends:** district time series with a range slider, monthly flag rate, a year × month calendar of NDVI anomaly, seasonal cycles by year, and rainfall vs vegetation anomaly. Click a point or bar to jump the whole dashboard to that month.
* **Compare months:** per-pixel NDVI/NDMI change between any two months, with a map and histogram.
* **Field samples:** upload a CSV of test records to get the satellite and weather context for each sample (nearest 1 km sample pixel), then download the result.
* **Model:** stability, sensitivity, the weather-confound ablation, and the flagged-vs-normal decision space.

### Deploy the dashboard (Streamlit Community Cloud)

The last pipeline step writes a compact bundle to `data/dashboard/` (about 6 MB, committed to Git), so the hosted app doesn't need to run the pipeline.

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. **Create app** → repository `Keshav0141/GeoAgriSense`, branch `main`, main file `dashboard/app.py`.
3. Under **Advanced settings**, choose Python 3.11 and deploy.

After re-running the pipeline, commit `data/dashboard/` and push; the app redeploys automatically. (Vercel and other serverless hosts can't run Streamlit, which needs a long-running server.)

### Attaching context to field test records

```powershell
python -m src.integrate_field_samples my_samples.csv -o samples_with_context.csv
```

Input schema: `data/templates/field_samples_template.csv`. Required columns are `sample_id, latitude, longitude, collected_at`. For each record the output adds NDVI/NDMI at the exact location from that month's composite, a same-location same-month baseline and z-score from other years, monthly rainfall, temperature and humidity, and a `qa` column explaining any missing context (bad coordinates, duplicate ID, outside study area, no data at location). No diagnostic data ship with this repository.

## Data sources

| Source | Used | Notes |
|---|---|---|
| [DiCRA](https://dicra.nabard.org/data-catalogue) STAC `https://dicra.nabard.org/api-stac` | `ndvi`, `ndmi` collections, state `tamilnadu`; district GeoJSON asset | Monthly composites stamped on month end, ~101 m, EPSG:3857. Licence: see item 5 above. |
| [NASA POWER](https://power.larc.nasa.gov/) daily point API v2 | `PRECTOTCORR` (mm/day), `T2M` (°C), `RH2M` (%) at 10.787 N, 79.137 E | Sources MERRA-2 / GEOS-IT, ~0.5° grid: regional context only. |

## Methods in brief

* **Sampling.** Every 10th pixel in each direction inside the district polygon, on the NDVI grid. NDMI comes from the same month's composite (tolerance 45 days, which in practice is always the same month).
* **Quality.** NaN is no data. Values outside [-1, 1] are dropped. Joint NDVI = NDMI = 0 is masked as a gap fill. Pixels whose median NDVI is below 0.15 (water, built-up, 103 of 3,493 pixels) are excluded from modelling.
* **Baseline.** For each observation, the mean and standard deviation of the *same pixel, same calendar month, other years* (leave-one-out, at least 3 other years). This stops an extreme value from shrinking its own z-score.
* **Model.** `StandardScaler` → `IsolationForest(n_estimators=300, contamination=0.02)` on `ndvi, ndmi, ndvi_anomaly_z, ndmi_anomaly_z`. Rows with missing features are left unscored rather than imputed.
* **Checks.** Seed stability, contamination sensitivity (1 / 2 / 5 %), comparison with a transparent `z ≤ −2` rule, and ablations with weather added and with z-scores removed.
* **Weather.** Month-level Spearman correlation between district-mean NDVI/NDMI z and rainfall anomaly (lags 0 and 1).

Details and results: [docs/technical_report.md](docs/technical_report.md). Field definitions: [docs/data_dictionary.md](docs/data_dictionary.md).

## Repository layout

```
GeoAgriSense/
├── run_pipeline.py
├── src/
│   ├── config.py               .env-driven settings and paths
│   ├── utils.py                logging, HTTP retries, JSON I/O
│   ├── discover_dicra.py       STAC collections + items
│   ├── download_boundary.py    DiCRA district polygon
│   ├── download_weather.py     NASA POWER daily
│   ├── download_satellite.py   COG window clipping + manifest
│   ├── features.py             pure functions (tested)
│   ├── build_features.py       feature table
│   ├── detect_anomalies.py     model, sensitivity, ablations
│   ├── make_figures.py         PNG figures + Folium map
│   ├── export_dashboard_data.py compact bundle for the hosted dashboard
│   └── integrate_field_samples.py
├── dashboard/app.py
├── tests/test_features.py
├── data/dashboard/             committed data bundle for the dashboard
├── data/templates/field_samples_template.csv
├── docs/                       technical report, data dictionary, proposal
└── results/figures/            generated figures
```

## Outputs

| File | Content |
|---|---|
| `data/raw/dicra_collections.json`, `dicra_items.json` | catalogue metadata and item list |
| `data/raw/study_area.geojson` | district polygon and its source URL |
| `data/raw/satellite_manifest.json` | per-raster provenance: item, URL, CRS handling, dtype, nodata, value stats |
| `data/raw/thanjavur_weather_daily.csv`, `weather_metadata.json` | POWER data, units and API header |
| `data/processed/environmental_features.csv` | pixel × month features |
| `data/processed/anomaly_results.csv` | features + flags + scores |
| `data/processed/feature_build_report.json`, `model_summary.json` | data-quality and model summaries |
| `data/processed/monthly_summary.csv` | district-level monthly table |
| `models/isolation_forest_pipeline.joblib` | fitted pipeline + feature list |
| `results/figures/` | figures and `anomaly_map.html` |

Raw and processed data are excluded from Git (see `.gitignore`); the small summaries are kept.

## Limitations

* No ground truth. Flags mark statistical rarity, not damage.
* Monthly composites hide events within the month. Cloud handling is whatever DiCRA applied upstream and isn't documented in the STAC metadata.
* The 2019–2026 baseline gives at most 7 other years per calendar month, so z-scores are noisy.
* The latest composite (Nov 2026) was produced on its stamp date and may be provisional.
* One weather point for 3,400 km².

## Next steps

1. Get the licence terms for the `ndvi`/`ndmi` STAC collections confirmed by DiCRA.
2. Add DiCRA `fldpaddy` (flooded paddy) and `lulc` layers to separate paddy flooding and transplanting from vegetation loss.
3. Compare flagged months with independent records, such as Mettur dam release dates, district crop reports and news of flooding or drought.
4. Replace POWER with gridded rainfall (e.g. IMD 0.25° or CHIRPS) so weather varies across pixels.
5. Ingest real field diagnostic records through `integrate_field_samples` and test whether results relate to environmental context.
