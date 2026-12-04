"""Step 6: unsupervised anomaly detection with Isolation Forest.

Design
------
* **Pixel-level model** on features that vary between pixels: NDVI, NDMI and
  their same-pixel, same-calendar-month leave-one-out z-scores.
* **Weather is not a pixel-level feature.** NASA POWER is a single point, so
  its values are identical for every pixel in a month. In the first run with
  weather included, Isolation Forest flagged 100 % of samples in Nov 2021
  (572 mm, the wettest month in the record): it was isolating unusual
  *months*, not unusual *places*. That variant is re-run here as an ablation
  so the effect stays documented.
* **Weather is analysed at month level** instead: district-mean NDVI/NDMI
  z-scores against monthly rainfall anomaly (lag 0 and 1 month).

Only vegetated pixels with a complete feature vector are modelled; others
keep `anomaly` = NaN rather than an imputed value.

Outputs
-------
data/processed/anomaly_results.csv (+ .parquet)
data/processed/model_summary.json
models/isolation_forest_pipeline.joblib
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import PATHS, SETTINGS
from src.utils import get_logger, utc_now, write_json

log = get_logger("detect_anomalies")

WEATHER = ["rainfall_mm", "temperature_c", "relative_humidity_pct"]


def load_features() -> pd.DataFrame:
    pq = PATHS.processed / "environmental_features.parquet"
    if pq.exists():
        return pd.read_parquet(pq)
    return pd.read_csv(PATHS.processed / "environmental_features.csv", parse_dates=["date", "month", "ndmi_date"])


def make_pipeline(contamination: float, seed: int) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("iforest", IsolationForest(n_estimators=SETTINGS.n_estimators, contamination=contamination,
                                    random_state=seed, n_jobs=-1)),
    ])


def fit_flags(X: pd.DataFrame, cols: list[str], contamination: float, seed: int) -> np.ndarray:
    p = make_pipeline(contamination, seed).fit(X[cols])
    return p.predict(X[cols]) == -1


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def containment(a: np.ndarray, b: np.ndarray) -> float:
    """Share of the smaller flagged set that is also in the larger one."""
    small = min(a.sum(), b.sum())
    return float((a & b).sum() / small) if small else 1.0


def max_month_rate(months: pd.Series, flags: np.ndarray) -> tuple[str, float]:
    r = pd.Series(flags, index=months.values).groupby(level=0).mean()
    return pd.Timestamp(r.idxmax()).strftime("%Y-%m"), round(float(r.max()), 4)


def month_level_context(df: pd.DataFrame) -> dict:
    veg = df[df["vegetated"].astype(bool)]
    m = veg.groupby("month").agg(ndvi_z=("ndvi_anomaly_z", "mean"), ndmi_z=("ndmi_anomaly_z", "mean"),
                                 rain_anom=("rainfall_anomaly_mm", "first")).sort_index()
    # Lag in calendar months, not rows: reindex to a full monthly range first.
    full = m.reindex(pd.date_range(m.index.min(), m.index.max(), freq="MS"))
    out = {}
    for target in ("ndvi_z", "ndmi_z"):
        for lag in (0, 1):
            pair = pd.concat([full[target], full["rain_anom"].shift(lag)], axis=1).dropna()
            out[f"spearman_{target}_vs_rain_anomaly_lag{lag}"] = {
                "rho": round(float(pair.iloc[:, 0].corr(pair.iloc[:, 1], method="spearman")), 3),
                "n_months": int(len(pair)),
            }
    return out


def main() -> None:
    PATHS.ensure()
    df = load_features()
    feats = [f for f in SETTINGS.model_features if f in df.columns]
    missing_feats = sorted(set(SETTINGS.model_features) - set(feats))
    if missing_feats:
        log.warning("Configured features not present: %s", missing_feats)
    if set(feats) & set(WEATHER):
        log.warning("Weather features are constant across pixels within a month; flags may mark whole months.")

    eligible = df["vegetated"].astype(bool) & df[feats].notna().all(axis=1)
    X = df.loc[eligible, feats + [w for w in WEATHER if w not in feats]]
    log.info("Modelling %d of %d rows (features: %s)", len(X), len(df), feats)
    if len(X) < 100:
        raise SystemExit("Too few complete rows to fit a model.")

    pipe = make_pipeline(SETTINGS.contamination, SETTINGS.random_state).fit(X[feats])
    df["anomaly"] = np.nan
    df["anomaly_score"] = np.nan
    df.loc[eligible, "anomaly"] = pipe.predict(X[feats])
    df.loc[eligible, "anomaly_score"] = pipe.decision_function(X[feats])
    df["model_eligible"] = eligible
    df["low_ndvi_rule"] = (df["ndvi_anomaly_z"] <= -2) & df["vegetated"].astype(bool)
    joblib.dump({"pipeline": pipe, "features": feats, "trained_at": utc_now()},
                PATHS.models / "isolation_forest_pipeline.joblib")

    base = df.loc[eligible, "anomaly"].to_numpy() == -1
    months = df.loc[eligible, "month"]

    log.info("Sensitivity runs ...")
    sens = []
    for c in (0.01, 0.02, 0.05):
        for seed in range(3):
            f = base if (c == SETTINGS.contamination and seed == SETTINGS.random_state) else \
                fit_flags(X, feats, c, seed)
            sens.append({"contamination": c, "seed": seed, "n_flagged": int(f.sum()),
                         "jaccard_vs_default": round(jaccard(f, base), 4),
                         "containment_vs_default": round(containment(f, base), 4)})
    same_c = [s for s in sens if s["contamination"] == SETTINGS.contamination]

    wx_feats = feats + [w for w in WEATHER if w not in feats]
    with_wx = fit_flags(X, wx_feats, SETTINGS.contamination, SETTINGS.random_state)
    no_z = [f for f in feats if not f.endswith("_anomaly_z")]
    raw_only = fit_flags(X, no_z, SETTINGS.contamination, SETTINGS.random_state) if no_z else base

    rule = df.loc[eligible, "low_ndvi_rule"].to_numpy()
    by_month = pd.Series(base, index=months.values).groupby(level=0).mean().sort_values(ascending=False)

    summary = {
        "run_at": utc_now(),
        "algorithm": "IsolationForest (scikit-learn) on standardized pixel-level features",
        "features": feats,
        "parameters": {"contamination": SETTINGS.contamination, "n_estimators": SETTINGS.n_estimators,
                       "random_state": SETTINGS.random_state},
        "n_rows_total": int(len(df)),
        "n_rows_modelled": int(eligible.sum()),
        "n_excluded_non_vegetated": int((~df["vegetated"].astype(bool)).sum()),
        "n_excluded_incomplete": int((df["vegetated"].astype(bool) & ~eligible).sum()),
        "n_flagged": int(base.sum()),
        "flag_rate": round(float(base.mean()), 4),
        "max_month_flag_rate": max_month_rate(months, base),
        "flagged_feature_medians": X[base][wx_feats].median().round(4).to_dict(),
        "unflagged_feature_medians": X[~base][wx_feats].median().round(4).to_dict(),
        "flagged_low_vs_high_ndvi_z": {"z<0": int((X[base]["ndvi_anomaly_z"] < 0).sum()),
                                       "z>=0": int((X[base]["ndvi_anomaly_z"] >= 0).sum())},
        "low_ndvi_rule": {
            "definition": "ndvi_anomaly_z <= -2 on vegetated pixels",
            "n_flagged": int(rule.sum()),
            "overlap_with_iforest": int((rule & base).sum()),
            "share_of_iforest_flags_with_z_le_-2": round(float((rule & base).sum() / max(base.sum(), 1)), 4),
            "jaccard_with_iforest": round(jaccard(rule, base), 4),
        },
        "sensitivity": sens,
        "seed_stability_jaccard": {
            "min": min(s["jaccard_vs_default"] for s in same_c if s["seed"] != SETTINGS.random_state)
            if any(s["seed"] != SETTINGS.random_state for s in same_c) else None,
            "mean": float(np.mean([s["jaccard_vs_default"] for s in same_c if s["seed"] != SETTINGS.random_state]))
            if any(s["seed"] != SETTINGS.random_state for s in same_c) else None,
        },
        "ablation_with_weather": {
            "features": wx_feats,
            "jaccard_vs_default": round(jaccard(with_wx, base), 4),
            "max_month_flag_rate": max_month_rate(months, with_wx),
            "note": "Weather is identical for all pixels in a month; this variant isolates unusual months.",
        },
        "ablation_without_z_scores": {
            "features": no_z,
            "jaccard_vs_default": round(jaccard(raw_only, base), 4),
            "max_month_flag_rate": max_month_rate(months, raw_only),
        },
        "month_level_weather_context": month_level_context(df),
        "top_months_by_flag_rate": {pd.Timestamp(k).strftime("%Y-%m"): round(float(v), 4)
                                    for k, v in by_month.head(10).items()},
    }
    write_json(PATHS.processed / "model_summary.json", summary)

    df.to_csv(PATHS.processed / "anomaly_results.csv", index=False)
    try:
        df.to_parquet(PATHS.processed / "anomaly_results.parquet", index=False)
    except Exception:  # noqa: BLE001
        pass
    log.info("Flagged %d / %d (%.2f%%); max month rate %s", base.sum(), len(base), 100 * base.mean(),
             summary["max_month_flag_rate"])
    log.info("With weather: max month rate %s, Jaccard vs default %.3f",
             summary["ablation_with_weather"]["max_month_flag_rate"],
             summary["ablation_with_weather"]["jaccard_vs_default"])
    log.info("Seed stability Jaccard: %s", summary["seed_stability_jaccard"])


if __name__ == "__main__":
    main()
