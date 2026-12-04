"""Step 4: clip DiCRA statewide COGs to the study area.

Each DiCRA item is a statewide Cloud-Optimized GeoTIFF. We read only the
window covering the study-area polygon via HTTP range requests, mask pixels
outside the polygon, and write a small local GeoTIFF per (collection, date).

Raster metadata needed to interpret values (dtype, nodata, scale/offset,
CRS, resolution, band description) is recorded in the manifest for every
file so nothing about units is assumed.

Outputs
-------
data/raw/rasters/<collection>/<YYYY-MM-DD>.tif
data/raw/satellite_manifest.json
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds

from src.config import PATHS, SETTINGS
from src.utils import get_logger, read_json, utc_now, write_json

log = get_logger("download_satellite")

GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff",
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "VSI_CACHE": "TRUE",
}


def resolve_crs(src_crs, stac_epsg: int | None) -> tuple[CRS, bool]:
    """Return a usable CRS and whether the STAC `proj:epsg` override was applied.

    DiCRA GeoTIFFs (checked Dec 2026) carry only a LOCAL_CS named
    "WGS 84 / Pseudo-Mercator" with no EPSG code, which PROJ cannot
    transform. The STAC item states proj:epsg=3857, and with that CRS the
    raster bounds match the item bbox exactly, so the item value is used.
    """
    epsg = src_crs.to_epsg() if src_crs else None
    if epsg:
        return CRS.from_epsg(epsg), False
    if stac_epsg:
        return CRS.from_epsg(int(stac_epsg)), True
    raise ValueError(f"Raster CRS {src_crs!r} has no EPSG code and STAC gives none")


def clip_one(href: str, aoi: gpd.GeoDataFrame, out_path, stac_epsg: int | None = None) -> dict:
    """Clip a (remote or local) raster to the AOI polygon and save it."""
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(href) as src:
            crs, overridden = resolve_crs(src.crs, stac_epsg)
            aoi_src = aoi.to_crs(crs)
            window = from_bounds(*aoi_src.total_bounds, transform=src.transform)
            window = window.round_offsets().round_lengths()
            data = src.read(1, window=window, boundless=True, masked=False)
            transform = src.window_transform(window)
            nodata = src.nodata
            fill = nodata if nodata is not None else np.nan
            if not np.issubdtype(data.dtype, np.floating) and nodata is None:
                raise ValueError("Integer raster without nodata value; cannot mask safely")

            outside = geometry_mask(aoi_src.geometry, out_shape=data.shape, transform=transform, invert=False)
            data = data.copy()
            data[outside] = fill

            meta = {
                "src_crs_raw": src.crs.to_wkt() if src.crs else None,
                "crs_used": crs.to_string(),
                "crs_overridden_from_stac": overridden,
                "src_res": list(src.res),
                "dtype": str(src.dtypes[0]),
                "nodata": nodata,
                "scales": list(src.scales),
                "offsets": list(src.offsets),
                "units": list(src.units) if src.units else None,
                "band_description": src.descriptions[0] if src.descriptions else None,
                "tags": src.tags(),
                "band_tags": src.tags(1),
                "overviews": src.overviews(1),
            }
            profile = {
                "driver": "GTiff", "height": data.shape[0], "width": data.shape[1], "count": 1,
                "dtype": data.dtype, "crs": crs, "transform": transform, "nodata": fill,
                "compress": "deflate", "tiled": True, "blockxsize": 256, "blockysize": 256,
            }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data, 1)
        dst.update_tags(source_href=href)

    valid = data[~outside]
    valid = valid[np.isfinite(valid)] if nodata is None else valid[(valid != nodata) & np.isfinite(valid)]
    meta.update({
        "clip_shape": list(data.shape),
        "pixels_in_aoi": int((~outside).sum()),
        "valid_pixels": int(valid.size),
        "value_min": float(valid.min()) if valid.size else None,
        "value_max": float(valid.max()) if valid.size else None,
        "value_mean": float(valid.mean()) if valid.size else None,
        "exact_zero_fraction": float((valid == 0).mean()) if valid.size else None,
    })
    return meta


def main(max_workers: int | None = None) -> None:
    PATHS.ensure()
    aoi = gpd.read_file(PATHS.raw / "study_area.geojson")
    items = [i for i in read_json(PATHS.raw / "dicra_items.json")["items"] if i.get("data_href")]
    manifest_path = PATHS.raw / "satellite_manifest.json"
    previous = {}
    if manifest_path.exists():
        previous = {(e["collection"], e["date"]): e for e in read_json(manifest_path).get("files", [])
                    if e.get("status") == "ok"}

    tasks = []
    for it in items:
        date = it["datetime"][:10]
        out = PATHS.rasters / it["collection"] / f"{date}.tif"
        key = (it["collection"], date)
        if out.exists() and key in previous:
            continue
        tasks.append((it, date, out))
    log.info("%d rasters to clip (%d already cached)", len(tasks), len(previous))

    results = list(previous.values())
    workers = max_workers or int(os.getenv("DOWNLOAD_WORKERS", "6"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(clip_one, it["data_href"], aoi, out, it.get("proj_epsg")): (it, date, out) for it, date, out in tasks}
        for n, fut in enumerate(as_completed(futs), 1):
            it, date, out = futs[fut]
            entry = {
                "collection": it["collection"], "date": date, "item_id": it["item_id"],
                "asset_href": it["data_href"], "local_path": str(out.relative_to(PATHS.root)),
                "retrieved_at": utc_now(),
            }
            try:
                entry.update(fut.result())
                entry["status"] = "ok"
            except Exception as exc:  # noqa: BLE001
                entry.update({"status": "error", "error": repr(exc)})
                log.warning("Failed %s %s: %s", it["collection"], date, exc)
            results.append(entry)
            if n % 20 == 0 or n == len(tasks):
                log.info("  %d/%d done", n, len(tasks))

    results.sort(key=lambda e: (e["collection"], e["date"]))
    write_json(manifest_path, {
        "aoi": str((PATHS.raw / "study_area.geojson").relative_to(PATHS.root)),
        "files": results,
    })
    ok = sum(e["status"] == "ok" for e in results)
    log.info("Manifest: %d ok, %d failed", ok, len(results) - ok)


if __name__ == "__main__":
    main()
