"""Step 8: write a compact, committed data bundle for the hosted dashboard.

The full processed tables (~200 MB CSV) are not stored in Git. The dashboard
needs only a few columns, so this step writes them as a compressed Parquet
file (a few MB) plus the study-area polygon and the summary files, into
`data/dashboard/`. Commit that folder to deploy the dashboard without
re-running the pipeline on the host.
"""
from __future__ import annotations

import shutil

import geopandas as gpd
import pandas as pd

from src.config import PATHS
from src.utils import get_logger, utc_now, write_json

log = get_logger("export_dashboard_data")

BUNDLE = PATHS.data / "dashboard"
COLUMNS = [
    "date", "month", "pixel_id", "latitude", "longitude", "vegetated", "model_eligible",
    "ndvi", "ndmi", "ndvi_baseline_mean", "ndvi_anomaly_z", "ndmi_anomaly_z",
    "rainfall_mm", "anomaly", "anomaly_score", "low_ndvi_rule",
]


def main() -> None:
    BUNDLE.mkdir(parents=True, exist_ok=True)
    pq = PATHS.processed / "anomaly_results.parquet"
    df = pd.read_parquet(pq, columns=COLUMNS) if pq.exists() else \
        pd.read_csv(PATHS.processed / "anomaly_results.csv", usecols=COLUMNS, parse_dates=["date", "month"])

    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype("float32")
    df["pixel_id"] = df["pixel_id"].astype("category")
    out = BUNDLE / "anomaly_results.parquet"
    df.to_parquet(out, index=False, compression="zstd")

    aoi = gpd.read_file(PATHS.raw / "study_area.geojson")
    aoi[["district_name", "geometry"]].to_crs(4326).to_file(BUNDLE / "study_area.geojson", driver="GeoJSON")
    for name in ("monthly_summary.csv", "model_summary.json", "feature_build_report.json"):
        shutil.copy2(PATHS.processed / name, BUNDLE / name)
    write_json(BUNDLE / "bundle_info.json", {"exported_at": utc_now(), "rows": len(df), "columns": COLUMNS})
    log.info("Dashboard bundle: %d rows, %.1f MB -> %s", len(df), out.stat().st_size / 1e6,
             BUNDLE.relative_to(PATHS.root))


if __name__ == "__main__":
    main()
