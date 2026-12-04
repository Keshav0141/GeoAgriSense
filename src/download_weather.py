"""Step 3: download daily NASA POWER weather for the study-area point.

Parameters
----------
PRECTOTCORR  bias-corrected precipitation, mm/day
T2M          air temperature at 2 m, degC
RH2M         relative humidity at 2 m, %

POWER data are on a ~0.5 x 0.625 degree grid: regional context only.

Outputs
-------
data/raw/thanjavur_weather_daily.csv
data/raw/weather_metadata.json   (parameter units and API header as returned)
"""
from __future__ import annotations

import pandas as pd

from src.config import PATHS, SETTINGS
from src.utils import get_logger, http_session, utc_now, write_json

log = get_logger("download_weather")

PARAMS = ["PRECTOTCORR", "T2M", "RH2M"]


def fetch(start: str, end: str) -> dict:
    s = http_session()
    params = {
        "parameters": ",".join(PARAMS),
        "community": "AG",
        "longitude": SETTINGS.power_lon,
        "latitude": SETTINGS.power_lat,
        "start": start.replace("-", ""),
        "end": end.replace("-", ""),
        "format": "JSON",
        "time-standard": "UTC",
    }
    r = s.get(SETTINGS.power_url, params=params, timeout=180)
    r.raise_for_status()
    return r.json()


def to_frame(payload: dict, fill_value: float) -> pd.DataFrame:
    p = payload["properties"]["parameter"]
    df = pd.DataFrame({k: pd.Series(v) for k, v in p.items()})
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df.index.name = "date"
    df = df.replace(fill_value, float("nan"))
    return df.reset_index()


def main() -> None:
    PATHS.ensure()
    # POWER can lag real time by a few days; clip the end date to "today - 7d".
    end = min(pd.Timestamp(SETTINGS.end_date), pd.Timestamp.today().normalize() - pd.Timedelta(days=7))
    start = pd.Timestamp(SETTINGS.start_date)
    log.info("NASA POWER %s..%s at (%.3f, %.3f)", start.date(), end.date(), SETTINGS.power_lat, SETTINGS.power_lon)
    payload = fetch(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))

    header = payload.get("header", {})
    fill = header.get("fill_value", -999.0)
    df = to_frame(payload, fill)
    out = PATHS.raw / "thanjavur_weather_daily.csv"
    df.to_csv(out, index=False)

    write_json(PATHS.raw / "weather_metadata.json", {
        "retrieved_at": utc_now(),
        "endpoint": SETTINGS.power_url,
        "latitude": SETTINGS.power_lat,
        "longitude": SETTINGS.power_lon,
        "parameters": payload.get("parameters", {}),
        "header": header,
        "missing_counts": df[PARAMS].isna().sum().to_dict(),
    })
    log.info("Saved %d daily rows -> %s; missing=%s", len(df), out.name, df[PARAMS].isna().sum().to_dict())


if __name__ == "__main__":
    main()
