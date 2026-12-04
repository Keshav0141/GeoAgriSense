# GeoAgriSense Technical Report

*Run date: 4 December 2026. All figures and numbers come from the executed pipeline (`data/processed/model_summary.json`, `feature_build_report.json`, `monthly_summary.csv`).*

## Executive summary

GeoAgriSense aligns eight years of monthly satellite vegetation indices with regional weather for Thanjavur district and flags pixel-months whose vegetation is unusual for that place and season.

* The pipeline ran end to end on live DiCRA and NASA POWER data: 182 rasters, 3,493 pixel samples, 317,863 pixel-months, no download failures.
* Running on real data exposed four problems that would have corrupted the results if missed. They are handled in code and documented below: a missing raster CRS, no nodata value, a zero-fill artefact in the latest composite, and a weather confound in the first model design.
* Isolation Forest, applied to vegetation features only, flagged 5,393 pixel-months (2 %). 64 % of flags have NDVI at least 2 standard deviations below that pixel's same-month history. Flag sets are fairly stable across random seeds (Jaccard 0.83).
* At month level, district NDVI anomaly is weakly positively related to rainfall anomaly (Spearman ρ = 0.27, n = 91 months).
* The strongest district-wide low-NDVI period is May–July 2019 (mean z down to −2.6 in June). Nothing in this pipeline can explain it; it is a lead to check against independent records.
* There is no ground truth, so these are exploratory flags, not detections.

## Study area

- **Study area:** Thanjavur district, Tamil Nadu, India (Cauvery delta; mainly paddy).
- **Boundary:** DiCRA district polygon `TND0037`, area 3,425.7 km², taken from the `district` GeoJSON asset of STAC item `tamilnadu_ndmi_20261130`. Bounds 78.776–79.573 E, 10.136–11.184 N.
- **Study period:** January 2019 – November 2026 (95 months; 91 with rasters).
- **Rationale:** an agricultural district with a strong monsoon-driven cycle, available in an open catalogue with a published boundary. It is a test bed for the workflow, not a claim about Thanjavur specifically.

## Data provenance

| Source | Collection / parameter | Dates | Resolution | Licence | Retrieval date |
|---|---|---|---|---|---|
| DiCRA STAC | `ndvi`, `ndmi` (state `tamilnadu`, monthly composites) | 2019-01-31 … 2026-11-30, 91 each | ~101.19 m, EPSG:3857 | STAC collection says `proprietary`; catalogue page says CC-BY 4.0. **Unresolved, to confirm with DiCRA.** | 2026-12-04 |
| DiCRA | district boundary GeoJSON (asset `district`) | item of 2026-11-30 | vector | as above | 2026-12-04 |
| NASA POWER Daily API v2.10.5 | `PRECTOTCORR` (mm/day), `T2M` (°C), `RH2M` (%), community AG | 2019-01-01 … 2026-11-27 (2,888 days) | native ~0.5° (MERRA-2 / GEOS-IT) | NASA open data | 2026-12-04 |

Every raster's item ID, asset URL, CRS handling, dtype, nodata and value statistics are in `data/raw/satellite_manifest.json`.

## Data quality

- **Missing observations:** STAC lists 95 monthly items per index for the period, but 4 have no GeoTIFF asset: 2020-06, 2021-09, 2021-10, 2022-04. There are no NDMI-without-NDVI months. Weather has no missing days.
- **CRS:** 172 of 182 COGs have only `LOCAL_CS["WGS 84 / Pseudo-Mercator"]`, with no EPSG code, so they can't be reprojected. The STAC items give `proj:epsg = 3857`, and with that CRS the raster bounds equal the item bbox to within rounding. The STAC CRS is used and the override is recorded per file.
- **Raster nodata:** `nodata` is unset; missing pixels are NaN. Values are physical index values (no scale factor), quantised to 0.01.
- **Zero-fill artefact:** the share of pixels where NDVI **and** NDMI are both exactly 0 is about 0 in most months but **17.6 % in Nov 2026**, identical in both layers. Joint zeros are masked as gap fill: 644 pixel-months (Nov 2026: 623; Oct 2026: 18; three single cases). Before this fix, those pixels produced about 580 spurious flags and roughly doubled the apparent Nov 2026 NDVI deficit (district mean z −2.29 before, −1.08 after).
- **Cloud / quality handling:** done upstream by DiCRA and not described in STAC metadata. The valid-pixel fraction drops in monsoon months (e.g. Jan 2021: 27 %; Jul 2020: 45 %; Nov 2021: 50 %). Overall 11.9 % of pixel-months have no NDVI.
- **Spatial alignment:** all NDVI and NDMI composites share one grid, so pixels are sampled at the same map coordinates. Weather is one point for the whole district.
- **Temporal alignment:** composites are matched to weather by calendar month. NDMI is matched to NDVI within 45 days, which is the same month in every case.

## Exploratory analysis

![Time series](../results/figures/02_ndvi_rainfall_timeseries.png)

![Seasonal cycle](../results/figures/03_seasonal_cycle.png)

Mean seasonal cycle over vegetated pixels, 2019–2026:

| | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NDVI | 0.60 | 0.46 | 0.40 | 0.41 | 0.50 | 0.52 | 0.48 | 0.51 | 0.53 | 0.53 | 0.58 | 0.64 |
| NDMI | 0.18 | 0.05 | 0.00 | 0.02 | 0.08 | 0.10 | 0.09 | 0.10 | 0.13 | 0.18 | 0.24 | 0.25 |
| Rain (mm) | 54 | 15 | 17 | 22 | 81 | 63 | 70 | 116 | 117 | 178 | 287 | 152 |

Vegetation greenness and moisture peak in December–January, after the northeast-monsoon rains of October–December, and bottom out in March–April. That fits the main *samba* paddy season, though this analysis doesn't test crop calendars directly.

## Feature engineering

- **Sampling:** every 10th pixel of the clipped grid inside the polygon gives 3,493 pixel centres at about 1 km spacing. Pixels with median NDVI < 0.15 (103 pixels; water, built-up, coast) are kept in the table but not modelled.
- **Indices:** raw values are converted with `value × scale + offset` (scale 1, offset 0 here). Values outside [-1, 1] and joint zero-fills are set to NaN.
- **Weather:** `rainfall_mm` = monthly sum of daily `PRECTOTCORR`; `temperature_c` and `relative_humidity_pct` = monthly means. Months with fewer than 25 valid days are set to NaN (none occurred). `rainfall_anomaly_mm` = rainfall minus that calendar month's 2019–2026 mean.
- **Baseline:** for pixel *p*, calendar month *m* and year *y*, the baseline uses NDVI at (*p*, *m*) in all years except *y* (leave-one-out), with at least 3 such years. `ndvi_anomaly_z = (x − mean) / sd`. Same for NDMI. 12.6 % of all rows lack a z-score. Almost all of these lack NDVI itself (11.9 %); among vegetated rows with valid NDVI, only 0.8 % lack a baseline, spread evenly across years.

## Anomaly detection

- **Algorithm:** scikit-learn `IsolationForest` after `StandardScaler`.
- **Features:** `ndvi`, `ndmi`, `ndvi_anomaly_z`, `ndmi_anomaly_z`.
- **Parameters:** `n_estimators = 300`, `contamination = 0.02`, `random_state = 42`.
- **Number of observations:** 269,651 modelled out of 317,863. Excluded: 9,373 non-vegetated, 38,839 with an incomplete feature vector (left unscored, not imputed).
- **Number flagged:** 5,393 (2.00 %; this rate is fixed by `contamination`).

### Why weather is not a model feature

The first design included rainfall, temperature and humidity. Because they come from one NASA POWER point, they are identical for every pixel in a month. With them included, **100 % of Nov 2021 pixels were flagged**. That month had 572 mm of rain, the wettest in the record, and yet its mean NDVI z-score is +0.79, so vegetation was normal or greener than usual. The model was finding an unusual month, not unusual places. The final model uses only features that vary between pixels, and the weather variant is kept as an ablation (below).

### Sensitivity analysis

| Check | Result |
|---|---|
| Seed stability (contamination 0.02, seeds 0–2 vs 42) | Jaccard 0.81–0.84 (mean 0.83); 89–91 % of flags shared |
| Contamination 0.01 | 2,697 flags, all contained in the 0.02 set |
| Contamination 0.05 | 13,483 flags, containing all 0.02 flags |
| Compared with `z ≤ −2` rule | Rule flags 19,823; 3,443 shared; 64 % of model flags satisfy the rule |
| Ablation: + weather features | Jaccard 0.35 vs final; one month flagged at 100 % (Nov 2021) |
| Ablation: no z-scores (raw NDVI/NDMI only) | Jaccard 0.15 vs final; flags have median NDVI 0.20 with NDMI 0.40, 48 % in Oct–Dec |

The nested flag sets across contamination levels show the ranking is consistent, and only the cut-off moves. Removing the z-scores changes the flags almost completely. Without them the model flags the low-NDVI / high-NDMI combination typical of standing water or flooded fields in the monsoon months: a seasonal land-surface state, not a departure from normal. The z-scores are what make the flags about *departure from that pixel's usual behaviour*.

## Results

**Flagged pixels vs the rest (medians):**

| | NDVI | NDMI | NDVI z | NDMI z |
|---|---|---|---|---|
| Flagged | 0.35 | 0.10 | −3.44 | −2.50 |
| Not flagged | 0.52 | 0.11 | +0.08 | +0.06 |

Of the 5,393 flags, 3,964 have negative NDVI z (lower greenness than usual) and 1,429 positive (unusually green).

**Months with the highest flag rate** (share of modelled pixels flagged): Jul 2019 14.2 %, Jun 2019 13.8 %, Dec 2024 11.3 %, Nov 2026 10.0 %, Nov 2022 6.9 %, Oct 2026 6.5 %.

![Flag rate by month](../results/figures/05_flag_rate_by_month.png)

**District-wide low-NDVI periods** (lowest mean NDVI z among vegetated pixels): Jun 2019 −2.64, Jul 2019 −2.03, May 2019 −1.95, Dec 2024 −1.60, Nov 2022 −1.47.

![Anomaly map June 2019](../results/figures/04_ndvi_anomaly_map_2019-06.png)

In June 2019 the deficit covers almost the whole district, not a few locations, so its cause is likely district-wide (rainfall, irrigation release timing, cropping decisions) rather than local. The pipeline can't tell these apart. **Lead to check:** compare with Mettur dam release dates and district crop-area statistics for 2019.

**Month-level weather relation (Spearman, vegetated-pixel means, n = 91 months, lag 1: n = 87):**

| | lag 0 | lag 1 month |
|---|---|---|
| NDVI z vs rainfall anomaly | ρ = 0.27 | ρ = 0.24 |
| NDMI z vs rainfall anomaly | ρ = 0.31 | ρ = 0.27 |

The relation is weak and positive. Wetter-than-usual months go slightly with greener and moister vegetation, but rainfall explains little of the month-to-month variation. That fits a canal-irrigated delta, where water supply depends on river releases more than local rain. That reading is a hypothesis; this analysis doesn't test it.

**Nov 2026 (latest composite).** After masking the zero-fill, mean NDVI z is −1.08 and the flag rate is 10 %. The composite was produced on its stamp date, so it may be provisional. Re-run when DiCRA updates it before reading anything into it.

## Limitations

- Unsupervised flags are not ground-truth crop stress labels; no accuracy can be measured.
- NASA POWER weather is regional context from one ~50 km cell.
- Cloud masking and compositing are done upstream by DiCRA and aren't documented in STAC; low valid fractions in monsoon months reduce coverage.
- At most 7 other years per calendar month for the baseline, so z-scores carry noticeable sampling noise.
- Pixel sampling at a 1 km stride is a subsample; field-scale (sub-100 m) patterns are not captured.
- The licence of the STAC NDVI/NDMI collections must be confirmed before maps are published.

## Future work

- Integrate field diagnostic sample records (module ready: `src/integrate_field_samples.py`).
- Add independent validation data: dam releases, district crop statistics, flood and drought reports.
- Add DiCRA `fldpaddy` and `lulc` to separate transplanting and flooding from vegetation loss.
- Use gridded rainfall (IMD 0.25°, CHIRPS 0.05°) so weather varies in space.
- Extend to other delta districts (Tiruvarur, Nagapattinam) to test whether patterns are regional.
- Run on a schedule as composites update and track how provisional months change.
