"""Run the full GeoAgriSense pipeline end to end.

    python run_pipeline.py              # all steps
    python run_pipeline.py --from build_features
    python run_pipeline.py --only make_figures
"""
from __future__ import annotations

import argparse
import importlib
import time

from src.utils import get_logger

STEPS = [
    "discover_dicra",
    "download_boundary",
    "download_weather",
    "download_satellite",
    "build_features",
    "detect_anomalies",
    "make_figures",
    "export_dashboard_data",
]

log = get_logger("pipeline")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--from", dest="start", choices=STEPS, help="start at this step")
    g.add_argument("--only", choices=STEPS, help="run a single step")
    a = ap.parse_args()
    steps = [a.only] if a.only else STEPS[STEPS.index(a.start):] if a.start else STEPS

    t0 = time.time()
    for step in steps:
        log.info("=== %s ===", step)
        t = time.time()
        importlib.import_module(f"src.{step}").main()
        log.info("=== %s finished in %.1fs ===", step, time.time() - t)
    log.info("Pipeline complete in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
