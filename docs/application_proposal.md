# GeoAgriSense
## Applied data-science project for HaKaL Inc.

**Proposed by:** Aryan Prasad  
**Focus:** Remote sensing, geospatial analytics, environmental data integration and machine learning

### 1. Motivation

HaKaL connects field-ready diagnostic measurements with environmental and geospatial context. GeoAgriSense builds one part of that workflow from open satellite and weather data: a reproducible way to answer *"what was the environment like where and when this sample was taken, and was it unusual?"*

### 2. Problem

Agricultural monitoring data are spread across satellite catalogues and weather services, with different grids, coordinate systems, time stamps and quality conventions. Before any model can be trusted, the observations have to be aligned in space and time and checked for artefacts. Results also need to be presented in a form that people outside the data team can use.

### 3. What has been built

A Python pipeline, run end to end on live data for Thanjavur district, Tamil Nadu (Jan 2019 – Nov 2026):

- **Ingestion:** discovers DiCRA monthly NDVI/NDMI composites through the STAC API, gets the official district polygon from DiCRA, and downloads NASA POWER daily weather.
- **Geospatial processing:** reads only the district window from statewide Cloud-Optimized GeoTIFFs (182 rasters), masks to the polygon and records provenance for every file.
- **Features:** 317,863 pixel-month rows with same-pixel, same-month, leave-one-out NDVI/NDMI z-scores and monthly weather.
- **Analytics:** Isolation Forest with seed and contamination sensitivity, a transparent rule-based comparison and feature ablations.
- **Visualisation:** static figures and a Streamlit dashboard (map, district trends, pixel history, flagged-sample table).
- **Field-data bridge:** a module that takes diagnostic records (sample ID, GPS, timestamp, result) and adds satellite and weather context at the exact location and month, with QA reasons for any gaps.
- **Engineering:** configuration in `.env`, cached downloads, logging, unit tests.

### 4. What running it on real data taught me

Four problems showed up only when the pipeline met real data. Each would have produced confident but wrong results:

1. Most DiCRA GeoTIFFs have no usable CRS. I fixed this from the STAC metadata and checked it against the item bounding box.
2. The rasters declare no nodata value. Missing pixels are NaN.
3. The latest composite has 17.6 % of pixels zero-filled in both indices. Unmasked, they made a false "district-wide vegetation decline" and about 580 spurious flags.
4. My first model used single-point weather as a pixel feature, which made it flag *every* pixel in the wettest month. I redesigned it to use pixel-varying features and analyse weather at month level.

These checks are the same kind of work that on-site diagnostics need before results can be compared across locations and dates.

### 5. Deliverables

1. Reproducible ingestion scripts with a provenance manifest. **Done.**
2. Processed geospatial/environmental feature table. **Done.**
3. Exploratory anomaly-detection prototype with sensitivity analysis. **Done.**
4. Interactive dashboard with maps and time trends. **Done.**
5. Technical report: methodology, provenance, data-quality findings, limitations. **Done.**
6. Field-sample integration module and input schema. **Done, tested on synthetic fixtures; waiting for real records.**

### 6. Relevance to HaKaL

The field-sample module is the link to HaKaL's work. Given a CSV of test results, it returns each sample with NDVI, NDMI, their deviation from that location's normal for the month, and regional weather. With real records, this supports questions like:

- Do positive or high-concentration results cluster in places or months with unusual vegetation or moisture?
- Which locations are environmentally unusual right now, and so worth testing?
- Is a batch of results affected by sampling location or season rather than the factor being measured?

The same design carries over to soil, water and livestock settings, using different satellite layers (water indices, land surface temperature, flood extent) in place of the vegetation indices.

### 7. Scientific limitations

Anomaly flags are exploratory. They are not confirmed crop stress, disease, contamination or yield loss. With no validated outcomes, no accuracy can be claimed. NASA POWER weather is regional context, not field-scale measurement. Monthly composites hide events within the month, and upstream cloud handling is not documented. The licence of the DiCRA STAC collections still needs confirming before maps are published.

### 8. Future extensions

- Integrate HaKaL diagnostic sample records and test whether results relate to environmental context.
- Validate flagged periods against independent records: dam releases, crop statistics, flood and drought reports.
- Add DiCRA flooded-paddy and land-cover layers, plus gridded rainfall.
- Add drone imagery for field-scale context.
- Extend to livestock, water and soil monitoring.
- Deploy as a scheduled cloud workflow as new composites arrive.
