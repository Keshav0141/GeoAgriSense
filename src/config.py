"""Central configuration for GeoAgriSense.

Values are read from environment variables (optionally loaded from a `.env`
file in the repository root) so that the study area, period and model
parameters can be changed without touching code.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_list(name: str, default: str) -> list[str]:
    return [v.strip() for v in _env(name, default).split(",") if v.strip()]


@dataclass(frozen=True)
class Paths:
    root: Path = ROOT
    data: Path = ROOT / "data"
    raw: Path = ROOT / "data" / "raw"
    rasters: Path = ROOT / "data" / "raw" / "rasters"
    processed: Path = ROOT / "data" / "processed"
    templates: Path = ROOT / "data" / "templates"
    models: Path = ROOT / "models"
    figures: Path = ROOT / "results" / "figures"
    logs: Path = ROOT / "logs"

    def ensure(self) -> None:
        for p in (self.raw, self.rasters, self.processed, self.models, self.figures, self.logs):
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Settings:
    # --- Data sources -----------------------------------------------------
    stac_url: str = _env("DICRA_STAC_URL", "https://dicra.nabard.org/api-stac")
    power_url: str = _env("POWER_URL", "https://power.larc.nasa.gov/api/temporal/daily/point")
    collections: list[str] = field(default_factory=lambda: _env_list("DICRA_COLLECTIONS", "ndvi,ndmi"))
    dicra_state: str = _env("DICRA_STATE", "tamilnadu")

    # --- Study area -------------------------------------------------------
    district_name: str = _env("DISTRICT_NAME", "Thanjavur")
    # Fallback bounding box (W,S,E,N) used for STAC search and when no
    # district polygon is available. Approximate; not an official boundary.
    bbox: tuple[float, float, float, float] = tuple(  # type: ignore[assignment]
        float(v) for v in _env_list("BBOX", "78.80,10.30,79.60,11.20")
    )
    power_lat: float = _env_float("POWER_LAT", 10.787)
    power_lon: float = _env_float("POWER_LON", 79.137)

    # --- Study period -----------------------------------------------------
    start_date: str = _env("START_DATE", "2019-01-01")
    end_date: str = _env("END_DATE", "2026-11-30")

    # --- Processing -------------------------------------------------------
    sample_stride: int = _env_int("SAMPLE_STRIDE", 10)          # every Nth raster pixel
    ndmi_max_days: int = _env_int("NDMI_MAX_DAYS", 45)          # temporal tolerance for NDMI match
    min_baseline_years: int = _env_int("MIN_BASELINE_YEARS", 3)  # other-year obs needed for a z-score
    min_pixel_median_ndvi: float = _env_float("MIN_PIXEL_MEDIAN_NDVI", 0.15)  # drop persistent water/built-up

    # --- Model ------------------------------------------------------------
    contamination: float = _env_float("IF_CONTAMINATION", 0.02)
    n_estimators: int = _env_int("IF_N_ESTIMATORS", 300)
    random_state: int = _env_int("RANDOM_STATE", 42)
    model_features: list[str] = field(default_factory=lambda: _env_list(
        "MODEL_FEATURES",
        "ndvi,ndmi,ndvi_anomaly_z,ndmi_anomaly_z",
    ))


PATHS = Paths()
SETTINGS = Settings()
