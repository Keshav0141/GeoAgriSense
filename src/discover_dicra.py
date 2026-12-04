"""Step 1: discover DiCRA STAC collections and items for the study area.

Outputs
-------
data/raw/dicra_collections.json  collection-level metadata (licence, extent, providers)
data/raw/dicra_items.json        item-level records (id, datetime, data asset URL, CRS)

Collection IDs, asset keys and item properties are read from the live
catalogue rather than hard-coded, so catalogue changes surface as log
warnings instead of silent failures.
"""
from __future__ import annotations

from src.config import PATHS, SETTINGS
from src.utils import get_logger, http_session, utc_now, write_json

log = get_logger("discover_dicra")


def list_collections(session) -> list[dict]:
    r = session.get(f"{SETTINGS.stac_url}/collections", timeout=60)
    r.raise_for_status()
    return r.json().get("collections", [])


def search_items(session, collection: str) -> list[dict]:
    """POST /search with bbox, datetime and a state filter; follows pagination."""
    body = {
        "collections": [collection],
        "bbox": list(SETTINGS.bbox),
        "datetime": f"{SETTINGS.start_date}T00:00:00Z/{SETTINGS.end_date}T23:59:59Z",
        "limit": 200,
    }
    if SETTINGS.dicra_state:
        body["query"] = {"dicra:state": {"eq": SETTINGS.dicra_state}}

    url = f"{SETTINGS.stac_url}/search"
    items: list[dict] = []
    while url:
        r = session.post(url, json=body, timeout=120)
        r.raise_for_status()
        page = r.json()
        items.extend(page.get("features", []))
        nxt = next((l for l in page.get("links", []) if l.get("rel") == "next"), None)
        if not nxt:
            break
        url = nxt["href"]
        body = nxt.get("body", body)
    return items


def summarise_item(item: dict) -> dict:
    props = item.get("properties", {})
    assets = item.get("assets", {})
    data_asset = assets.get("data") or next(
        (a for a in assets.values() if "tiff" in str(a.get("type", "")).lower()), None
    )
    return {
        "collection": item.get("collection"),
        "item_id": item.get("id"),
        "datetime": props.get("datetime"),
        "state": props.get("dicra:state"),
        "region_type": props.get("dicra:region_type"),
        "proj_epsg": props.get("proj:epsg"),
        "data_href": data_asset.get("href") if data_asset else None,
        "data_type": data_asset.get("type") if data_asset else None,
        "district_vector_href": assets.get("district", {}).get("href"),
        "bbox": item.get("bbox"),
        "updated": props.get("updated"),
    }


def main() -> None:
    PATHS.ensure()
    s = http_session()
    log.info("Querying %s", SETTINGS.stac_url)
    all_cols = list_collections(s)
    wanted = {c for c in SETTINGS.collections}
    found = [c for c in all_cols if c.get("id") in wanted]
    missing = wanted - {c["id"] for c in found}
    if missing:
        log.warning("Collections not found in catalogue: %s", sorted(missing))

    collections_meta = []
    for c in found:
        collections_meta.append({
            "id": c.get("id"),
            "title": c.get("title"),
            "description": c.get("description"),
            "license": c.get("license"),
            "providers": c.get("providers"),
            "extent": c.get("extent"),
            "keywords": c.get("keywords"),
            "summaries": c.get("summaries"),
        })
        log.info("Collection %-6s | licence=%s | temporal=%s", c["id"], c.get("license"),
                 c.get("extent", {}).get("temporal", {}).get("interval"))
    write_json(PATHS.raw / "dicra_collections.json",
               {"retrieved_at": utc_now(), "stac_url": SETTINGS.stac_url, "collections": collections_meta})

    records = []
    for cid in sorted(wanted - missing):
        items = search_items(s, cid)
        recs = [summarise_item(i) for i in items]
        no_asset = [r["item_id"] for r in recs if not r["data_href"]]
        if no_asset:
            log.warning("%s: %d items without a GeoTIFF data asset", cid, len(no_asset))
        records.extend(recs)
        dates = sorted(r["datetime"][:10] for r in recs if r["datetime"])
        log.info("%s: %d items (%s -> %s)", cid, len(recs), dates[0] if dates else "-", dates[-1] if dates else "-")

    write_json(PATHS.raw / "dicra_items.json", {
        "retrieved_at": utc_now(),
        "query": {"bbox": SETTINGS.bbox, "start": SETTINGS.start_date, "end": SETTINGS.end_date,
                  "state": SETTINGS.dicra_state},
        "items": records,
    })
    log.info("Wrote %d item records", len(records))


if __name__ == "__main__":
    main()
