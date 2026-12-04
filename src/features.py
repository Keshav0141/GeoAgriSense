"""Pure feature-engineering functions (no I/O) so they can be unit-tested."""
from __future__ import annotations

import numpy as np
import pandas as pd


def monthly_weather(daily: pd.DataFrame, min_days: int = 25) -> pd.DataFrame:
    """Aggregate NASA POWER daily data to calendar months.

    PRECTOTCORR (mm/day) is summed to mm/month; T2M and RH2M are averaged.
    Months with fewer than `min_days` valid precipitation days are set to NaN
    so a partial month is never reported as a dry month.
    """
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    g = d.groupby("month")
    out = pd.DataFrame({
        "rainfall_mm": g["PRECTOTCORR"].sum(min_count=1),
        "temperature_c": g["T2M"].mean(),
        "relative_humidity_pct": g["RH2M"].mean(),
        "weather_days": g["PRECTOTCORR"].count(),
    }).reset_index()
    short = out["weather_days"] < min_days
    out.loc[short, ["rainfall_mm", "temperature_c", "relative_humidity_pct"]] = np.nan
    # Rainfall departure from the same calendar month's mean over the period.
    cal = out["month"].dt.month
    out["rainfall_anomaly_mm"] = out["rainfall_mm"] - out.groupby(cal)["rainfall_mm"].transform("mean")
    return out


def match_nearest_dates(target: pd.Series, candidates: pd.Series, max_days: int) -> pd.Series:
    """For each target date, the nearest candidate date within `max_days` (else NaT)."""
    t = pd.DataFrame({"t": pd.to_datetime(target).values}).sort_values("t")
    c = pd.DataFrame({"c": pd.to_datetime(candidates).sort_values().unique()})
    m = pd.merge_asof(t, c, left_on="t", right_on="c", direction="nearest",
                      tolerance=pd.Timedelta(days=max_days))
    return pd.Series(m["c"].values, index=t.index).reindex(range(len(target))).set_axis(target.index)


def leave_one_out_baseline(df: pd.DataFrame, value: str = "ndvi", group: tuple[str, ...] = ("pixel_id", "cal_month"),
                           min_n: int = 3) -> pd.DataFrame:
    """Same-pixel, same-calendar-month baseline that excludes the observation itself.

    For observation x in a group with n valid values, the baseline uses the
    other n-1 values. This avoids the bias where an extreme value inflates
    its own baseline and shrinks its own z-score. Returns columns
    `<value>_baseline_mean`, `<value>_baseline_std`, `<value>_baseline_n`
    and `<value>_anomaly_z` (NaN where fewer than `min_n` other values or
    zero spread).
    """
    x = df[value]
    g = df.groupby(list(group))[value]
    n = g.transform("count")
    s = g.transform("sum")
    ss = g.transform(lambda v: (v ** 2).sum())

    valid = x.notna()
    n_o = (n - valid.astype(int)).astype(float)
    s_o = s - x.fillna(0)
    ss_o = ss - (x ** 2).fillna(0)
    mean_o = s_o / n_o
    var_o = (ss_o - n_o * mean_o ** 2) / (n_o - 1)
    var_o = var_o.where(var_o > 1e-12)  # numerical noise / zero spread -> NaN
    std_o = np.sqrt(var_o)

    ok = valid & (n_o >= min_n)
    out = pd.DataFrame(index=df.index)
    out[f"{value}_baseline_mean"] = mean_o.where(ok)
    out[f"{value}_baseline_std"] = std_o.where(ok)
    out[f"{value}_baseline_n"] = n_o.where(valid).astype("Int64")
    out[f"{value}_anomaly_z"] = ((x - mean_o) / std_o).where(ok)
    return out


def clean_index(values: np.ndarray, nodata, scale: float = 1.0, offset: float = 0.0,
                valid_range: tuple[float, float] = (-1.0, 1.0)) -> np.ndarray:
    """Convert raw raster values to physical index values with NaN for invalid."""
    v = values.astype("float64")
    if nodata is not None and not (isinstance(nodata, float) and np.isnan(nodata)):
        v[values == nodata] = np.nan
    v = v * scale + offset
    v[(v < valid_range[0]) | (v > valid_range[1])] = np.nan
    return v
