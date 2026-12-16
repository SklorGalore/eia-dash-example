"""EIA-930 data ingestion, cleaning, caching (Parquet), and analytical transforms."""

from __future__ import annotations

import glob
import pathlib
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = pathlib.Path(__file__).resolve().parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PARQUET_PATH = ROOT_DIR / "data" / "eia_load.parquet"

BA_METADATA: dict[str, dict[str, str]] = {
    "US48": {"name": "US Lower 48 (Aggregate)", "short": "US48", "region": "Contiguous U.S."},
    "PJM": {"name": "PJM Interconnection", "short": "PJM", "region": "Mid-Atlantic & Midwest"},
    "MISO": {"name": "Midcontinent ISO", "short": "MISO", "region": "Midwest & South"},
    "ERCO": {"name": "ERCOT (Texas)", "short": "ERCOT", "region": "Texas"},
    "CISO": {"name": "California ISO", "short": "CAISO", "region": "California"},
    "SWPP": {"name": "Southwest Power Pool", "short": "SPP", "region": "Central Plains"},
    "NYIS": {"name": "New York ISO", "short": "NYISO", "region": "New York"},
    "ISNE": {"name": "ISO New England", "short": "ISO-NE", "region": "New England"},
}

TARGET_BAS = ["PJM", "MISO", "ERCO", "CISO", "SWPP", "NYIS", "ISNE"]
BA_ORDER = ["US48", "PJM", "MISO", "ERCO", "CISO", "SWPP", "NYIS", "ISNE"]

SEASON_MAP = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Fall",
    10: "Fall",
    11: "Fall",
}
SEASON_ORDER = ["Winter", "Spring", "Summer", "Fall"]
DOW_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(",", "", regex=False), errors="coerce")


def _clean_forecast(df_ba: pd.DataFrame) -> pd.Series:
    """Null out zero-placeholders or extreme reporting glitches in Day-Ahead Forecast."""
    med = df_ba["demand_mw"].median()
    if pd.isna(med) or med <= 0:
        return df_ba["forecast_mw"]
    lo = med * 0.30
    hi = med * 2.60
    fc = df_ba["forecast_mw"].copy()
    bad = (fc <= lo) | (fc >= hi)
    fc[bad] = np.nan
    return fc


def build_parquet_from_raw() -> pd.DataFrame:
    """Parse raw EIA-930 six-month CSV files into a clean Parquet table."""
    files = sorted(glob.glob(str(RAW_DIR / "EIA930_BALANCE_*.csv")))
    if not files:
        raise FileNotFoundError(
            f"No EIA-930 CSV files found in {RAW_DIR}. Run `python fetch_data.py` first."
        )

    usecols = [
        "Balancing Authority",
        "Data Date",
        "Hour Number",
        "Local Time at End of Hour",
        "UTC Time at End of Hour",
        "Demand Forecast (MW)",
        "Demand (MW) (Adjusted)",
        "Net Generation (MW) (Adjusted)",
    ]

    frames: list[pd.DataFrame] = []
    for path in files:
        chunk = pd.read_csv(path, usecols=usecols, low_memory=False)
        frames.append(chunk)

    raw = pd.concat(frames, ignore_index=True)
    raw["demand_mw"] = _to_numeric(raw["Demand (MW) (Adjusted)"])
    raw["forecast_mw"] = _to_numeric(raw["Demand Forecast (MW)"])
    raw["net_gen_mw"] = _to_numeric(raw["Net Generation (MW) (Adjusted)"])
    raw["utc_dt"] = pd.to_datetime(raw["UTC Time at End of Hour"], format="%m/%d/%Y %I:%M:%S %p")
    raw["local_dt"] = pd.to_datetime(raw["Local Time at End of Hour"], format="%m/%d/%Y %I:%M:%S %p")
    raw["hour_ending"] = pd.to_numeric(raw["Hour Number"], errors="coerce")

    # Drop rows without valid adjusted demand or with near-zero reporting glitches (<30% of BA median)
    valid = raw.dropna(subset=["demand_mw", "utc_dt"]).copy()
    valid = valid[valid["demand_mw"] > 0].copy()
    ba_medians = valid.groupby("Balancing Authority")["demand_mw"].transform("median")
    valid = valid[valid["demand_mw"] >= ba_medians * 0.30].copy()
    ba_medians = valid.groupby("Balancing Authority")["demand_mw"].transform("median")
    # Filter individual BA forecast glitches before US48 aggregation
    fc_bad = (
        valid["forecast_mw"].isna()
        | (valid["forecast_mw"] <= 0)
        | (valid["forecast_mw"] < ba_medians * 0.25)
        | (valid["forecast_mw"] > ba_medians * 3.0)
    )
    valid.loc[fc_bad, "forecast_mw"] = np.nan

    # 1. Target major ISOs/RTOs (deduplicated by BA + UTC timestamp)
    iso = (
        valid[valid["Balancing Authority"].isin(TARGET_BAS)]
        .drop_duplicates(subset=["Balancing Authority", "utc_dt"])
        .copy()
    )
    iso = iso.rename(columns={"Balancing Authority": "ba"})
    # Clamp rare DST hour_ending 25 to 24 for clean 1..24 diurnal profiles
    iso["hour_ending"] = iso["hour_ending"].clip(1, 24).astype("int8")

    # Per-BA forecast cleaning
    cleaned_isos: list[pd.DataFrame] = []
    for ba, grp in iso.groupby("ba", sort=False):
        g = grp.copy()
        g["forecast_mw"] = _clean_forecast(g)
        cleaned_isos.append(g)
    iso_df = pd.concat(cleaned_isos, ignore_index=True)
    iso_df = iso_df[
        ["ba", "utc_dt", "local_dt", "hour_ending", "demand_mw", "forecast_mw", "net_gen_mw"]
    ]

    # 2. US48 aggregate across all Lower-48 demand-reporting BAs by UTC hour
    dedup_all = valid.drop_duplicates(subset=["Balancing Authority", "utc_dt"])
    us48_agg = (
        dedup_all.groupby("utc_dt", as_index=False)
        .agg(
            demand_mw=("demand_mw", "sum"),
            forecast_mw=("forecast_mw", "sum"),
            net_gen_mw=("net_gen_mw", "sum"),
            ba_count=("demand_mw", "count"),
            fc_count=("forecast_mw", "count"),
        )
    )
    # Keep complete UTC hours (>= 50 reporting BAs)
    us48_agg = us48_agg[us48_agg["ba_count"] >= 50].copy()
    # Null out US48 forecast where major BAs were missing forecasts or aggregate diverges wildly
    fc_ratio = us48_agg["forecast_mw"] / us48_agg["demand_mw"]
    us48_agg.loc[
        (us48_agg["fc_count"] < us48_agg["ba_count"] - 1)
        | (fc_ratio < 0.82)
        | (fc_ratio > 1.18),
        "forecast_mw",
    ] = np.nan
    # Convert UTC to US Eastern Time (standard reference clock for US48 load shapes)
    eastern = (
        us48_agg["utc_dt"]
        .dt.tz_localize("UTC")
        .dt.tz_convert("America/New_York")
        .dt.tz_localize(None)
    )
    us48_agg["local_dt"] = eastern
    # Hour Ending 1..24: 00:00 end-of-hour is HE 24 of prior day, 01:00 is HE 1
    he = eastern.dt.hour
    us48_agg["hour_ending"] = np.where(he == 0, 24, he).astype("int8")
    us48_agg["ba"] = "US48"
    us48_df = us48_agg[
        ["ba", "utc_dt", "local_dt", "hour_ending", "demand_mw", "forecast_mw", "net_gen_mw"]
    ]

    combined = pd.concat([us48_df, iso_df], ignore_index=True)
    # Derive calendar features based on local operating day (HE 24 belongs to previous calendar day)
    op_dt = combined["local_dt"] - pd.Timedelta(hours=1)
    combined["date"] = op_dt.dt.normalize()
    combined["year"] = op_dt.dt.year.astype("int16")
    combined["month"] = op_dt.dt.month.astype("int8")
    combined["day_of_year"] = op_dt.dt.day_of_year.astype("int16")
    combined["dow"] = op_dt.dt.day_of_week.astype("int8")  # 0=Mon..6=Sun
    combined["is_weekend"] = combined["dow"] >= 5
    combined["season"] = combined["month"].map(SEASON_MAP)

    # Drop incomplete trailing day if fewer than 18 hours exist for a BA on its last date
    counts_per_day = combined.groupby(["ba", "date"])["demand_mw"].transform("count")
    max_dates = combined.groupby("ba")["date"].transform("max")
    combined = combined[~((combined["date"] == max_dates) & (counts_per_day < 18))].copy()

    combined = combined.sort_values(["ba", "utc_dt"]).reset_index(drop=True)
    PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(PARQUET_PATH, index=False)
    return combined


@lru_cache(maxsize=1)
def load_dataset() -> pd.DataFrame:
    """Load the cached Parquet dataset (building from raw CSVs if needed)."""
    if PARQUET_PATH.exists():
        df = pd.read_parquet(PARQUET_PATH)
    else:
        df = build_parquet_from_raw()
    return df


def get_date_bounds(df: pd.DataFrame | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    data = load_dataset() if df is None else df
    return data["date"].min(), data["date"].max()


def filter_data(
    ba: str,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    seasons: list[str] | None = None,
) -> pd.DataFrame:
    """Filter dataset by Balancing Authority, operating date range, and seasons."""
    df = load_dataset()
    mask = df["ba"] == ba
    if start_date is not None:
        mask &= df["date"] >= pd.Timestamp(start_date)
    if end_date is not None:
        mask &= df["date"] <= pd.Timestamp(end_date)
    if seasons:
        mask &= df["season"].isin(seasons)
    return df.loc[mask].copy()


def compute_yoy_summary(
    ba: str, seasons: list[str] | None = None
) -> dict[str, Any]:
    """Compute matched-calendar-window 2026 vs 2025 YoY growth for a BA."""
    df = load_dataset()
    sub = df[df["ba"] == ba]
    if seasons:
        sub = sub[sub["season"].isin(seasons)]
    if sub.empty:
        return {"has_yoy": False}

    y2025 = sub[sub["year"] == 2025]
    y2026 = sub[sub["year"] == 2026]
    if y2025.empty or y2026.empty:
        return {"has_yoy": False}

    common_doys = set(y2025["day_of_year"]).intersection(set(y2026["day_of_year"]))
    if len(common_doys) < 14:
        return {"has_yoy": False}

    m25 = y2025[y2025["day_of_year"].isin(common_doys)]
    m26 = y2026[y2026["day_of_year"].isin(common_doys)]
    avg25, avg26 = m25["demand_mw"].mean(), m26["demand_mw"].mean()
    peak25, peak26 = m25["demand_mw"].max(), m26["demand_mw"].max()
    return {
        "has_yoy": True,
        "days_matched": len(common_doys),
        "avg_2025_gw": avg25 / 1000.0,
        "avg_2026_gw": avg26 / 1000.0,
        "avg_yoy_pct": (avg26 / avg25 - 1.0) * 100.0 if avg25 > 0 else np.nan,
        "peak_2025_gw": peak25 / 1000.0,
        "peak_2026_gw": peak26 / 1000.0,
        "peak_yoy_pct": (peak26 / peak25 - 1.0) * 100.0 if peak25 > 0 else np.nan,
    }


def compute_kpis(sub: pd.DataFrame, ba: str, seasons: list[str] | None = None) -> dict[str, Any]:
    """Compute executive KPI metrics for the filtered slice."""
    if sub.empty:
        return {"empty": True}

    demand_gw = sub["demand_mw"] / 1000.0
    peak_idx = sub["demand_mw"].idxmax()
    peak_row = sub.loc[peak_idx]
    peak_gw = float(peak_row["demand_mw"]) / 1000.0
    avg_gw = float(demand_gw.mean())
    min_gw = float(demand_gw.min())
    load_factor = (avg_gw / peak_gw * 100.0) if peak_gw > 0 else np.nan
    peak_to_min = (peak_gw / min_gw) if min_gw > 0 else np.nan
    total_twh = float(sub["demand_mw"].sum()) / 1_000_000.0
    n_days = max(1, int(sub["date"].nunique()))
    daily_avg_gwh = float(sub["demand_mw"].sum()) / 1_000.0 / n_days

    # Forecast accuracy (MAPE & bias)
    fc_valid = sub.dropna(subset=["forecast_mw", "demand_mw"])
    fc_valid = fc_valid[fc_valid["demand_mw"] > 0]
    if not fc_valid.empty:
        err = fc_valid["demand_mw"] - fc_valid["forecast_mw"]
        mape = float((err.abs() / fc_valid["demand_mw"]).mean() * 100.0)
        bias_mw = float(err.mean())
    else:
        mape = np.nan
        bias_mw = np.nan

    yoy = compute_yoy_summary(ba, seasons=seasons)

    return {
        "empty": False,
        "n_hours": len(sub),
        "n_days": n_days,
        "start_date": sub["date"].min(),
        "end_date": sub["date"].max(),
        "peak_gw": peak_gw,
        "peak_dt": peak_row["local_dt"],
        "peak_he": int(peak_row["hour_ending"]),
        "avg_gw": avg_gw,
        "min_gw": min_gw,
        "load_factor": load_factor,
        "peak_to_min": peak_to_min,
        "total_twh": total_twh,
        "daily_avg_gwh": daily_avg_gwh,
        "mape": mape,
        "bias_mw": bias_mw,
        "yoy": yoy,
    }


def compute_cross_iso_benchmark(seasons: list[str] | None = None) -> pd.DataFrame:
    """Compute 2025 vs 2026 YTD average & peak growth and load factor for all 8 BAs."""
    df = load_dataset()
    if seasons:
        df = df[df["season"].isin(seasons)]
    rows = []
    for ba in BA_ORDER:
        sub = df[df["ba"] == ba]
        if sub.empty:
            continue
        yoy = compute_yoy_summary(ba, seasons=seasons)
        avg_gw = sub["demand_mw"].mean() / 1000.0
        peak_gw = sub["demand_mw"].max() / 1000.0
        lf = (avg_gw / peak_gw * 100.0) if peak_gw > 0 else np.nan
        rows.append(
            {
                "ba": ba,
                "label": BA_METADATA[ba]["short"],
                "full_name": BA_METADATA[ba]["name"],
                "avg_gw": avg_gw,
                "peak_gw": peak_gw,
                "load_factor": lf,
                "avg_yoy_pct": yoy.get("avg_yoy_pct", np.nan),
                "peak_yoy_pct": yoy.get("peak_yoy_pct", np.nan),
            }
        )
    return pd.DataFrame(rows)


def compute_top_peak_days(sub: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return the top N highest-demand operating days in the filtered slice."""
    if sub.empty:
        return pd.DataFrame()
    idx = sub.groupby("date")["demand_mw"].idxmax()
    daily_peaks = sub.loc[idx, ["date", "year", "season", "hour_ending", "demand_mw", "forecast_mw"]].copy()
    daily_peaks["peak_gw"] = daily_peaks["demand_mw"] / 1000.0
    daily_peaks["forecast_gw"] = daily_peaks["forecast_mw"] / 1000.0
    daily_peaks = daily_peaks.sort_values("peak_gw", ascending=False).head(n).reset_index(drop=True)
    daily_peaks["date_label"] = daily_peaks["date"].dt.strftime("%b %d, %Y")
    return daily_peaks


if __name__ == "__main__":
    data = build_parquet_from_raw()
    print(f"Saved {len(data):,} rows to {PARQUET_PATH} ({PARQUET_PATH.stat().st_size / 1_048_576:.2f} MB)")
    print(
        data.groupby("ba")["demand_mw"]
        .agg(rows="count", min_gw=lambda s: s.min() / 1e3, mean_gw=lambda s: s.mean() / 1e3, peak_gw=lambda s: s.max() / 1e3)
        .round(2)
        .to_string()
    )
