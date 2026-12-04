"""Step 2: obtain the study-area district polygon.

DiCRA publishes a district-level GeoJSON alongside each raster item. We take
the polygon for `DISTRICT_NAME` from the most recent item and save only its
geometry and identifiers (the per-date zonal statistics are dropped).

If no polygon can be found, the configured bounding box is written instead
and flagged as approximate.

Output: data/raw/study_area.geojson
"""
from __future__ import annotations

import geopandas as gpd
from shapely.geometry import box

from src.config import PATHS, SETTINGS
from src.utils import get_logger, http_session, read_json, utc_now, write_json

log = get_logger("download_boundary")


def main() -> None:
    PATHS.ensure()
    out = PATHS.raw / "study_area.geojson"
    items = read_json(PATHS.raw / "dicra_items.json")["items"]
    candidates = sorted(
        (i for i in items if i.get("district_vector_href")),
        key=lambda i: i["datetime"], reverse=True,
    )
    s = http_session()
    for item in candidates[:3]:
        href = item["district_vector_href"]
        try:
            r = s.get(href, timeout=120)
            r.raise_for_status()
            gdf = gpd.GeoDataFrame.from_features(r.json()["features"], crs="EPSG:4326")
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not read %s: %s", href, exc)
            continue
        name_col = next((c for c in gdf.columns if "district" in c.lower() and "name" in c.lower()), None)
        if not name_col:
            log.warning("No district name column in %s", href)
            continue
        sel = gdf[gdf[name_col].str.lower() == SETTINGS.district_name.lower()]
        if sel.empty:
            log.warning("District %s not in %s", SETTINGS.district_name, href)
            continue
        keep = [c for c in ("uid", name_col, "area") if c in sel.columns]
        sel = sel[keep + ["geometry"]].rename(columns={name_col: "district_name"})
        sel["source"] = href
        sel["boundary_type"] = "DiCRA district polygon"
        sel["retrieved_at"] = utc_now()
        sel.to_file(out, driver="GeoJSON")
        b = sel.total_bounds
        log.info("Saved %s boundary (uid=%s) bounds=%s",
                 SETTINGS.district_name, sel.get("uid", ["?"]).iloc[0], [round(x, 4) for x in b])
        return

    log.warning("Falling back to approximate bounding box %s", SETTINGS.bbox)
    gdf = gpd.GeoDataFrame(
        {"district_name": [SETTINGS.district_name], "boundary_type": ["approximate bbox"],
         "source": ["config BBOX"], "retrieved_at": [utc_now()]},
        geometry=[box(*SETTINGS.bbox)], crs="EPSG:4326",
    )
    gdf.to_file(out, driver="GeoJSON")
    write_json(PATHS.raw / "boundary_warning.json", {"warning": "approximate bbox used"})


if __name__ == "__main__":
    main()
