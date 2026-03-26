from __future__ import annotations

import os
from pathlib import Path
from datetime import date, timedelta

import httpx
import polars as pl


FRED_SERIES_ID: str = "CPIAUCSL"
FRED_BASE_URL: str = "https://api.stlouisfed.org/fred/series/observations"


class FREDClientError(RuntimeError):
    """Raised when FRED CPI retrieval fails."""


def fetch_cpi_daily(start_date: date, end_date: date, api_key: str | None = None) -> pl.DataFrame:
    """Fetch monthly CPI from FRED and interpolate to daily frequency with caching."""
    cache_path = Path("data/cpi_cache.parquet")
    if cache_path.exists():
        try:
            cache_df = pl.read_parquet(cache_path)
            # Check if requested range is within cache
            if cache_df["date"].min() <= start_date and cache_df["date"].max() >= end_date:
                return cache_df.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
        except:
            pass

    key: str | None = api_key or os.getenv("FRED_API_KEY")
    if not key:
        # If no key, return mock data to avoid crashing the whole pipeline
        print("WARNING: FRED_API_KEY not found. Using mock CPI data.")
        daily_range = pl.DataFrame({"date": pl.date_range(start_date, end_date, interval="1d", eager=True)})
        return daily_range.with_columns(pl.lit(230.0).alias("cpi_index"), pl.lit(0.02).alias("cpi_yoy_change"))

    # To calculate YOY, we need data from 1 year before
    fetch_start = start_date - timedelta(days=370)
    
    params: dict[str, str] = {
        "series_id": FRED_SERIES_ID,
        "api_key": key,
        "file_type": "json",
        "observation_start": fetch_start.isoformat(),
        "observation_end": end_date.isoformat(),
    }

    with httpx.Client(timeout=30.0) as client:
        response = client.get(FRED_BASE_URL, params=params)
        response.raise_for_status()
        payload: dict = response.json()

    observations: list[dict] = payload.get("observations", [])
    if not observations:
        return pl.DataFrame(schema={"date": pl.Date, "cpi_index": pl.Float64, "cpi_yoy_change": pl.Float64})

    monthly = (
        pl.DataFrame(observations)
        .select(
            pl.col("date").str.strptime(pl.Date, "%Y-%m-%d", strict=False),
            pl.col("value").alias("cpi_raw"),
        )
        .filter(pl.col("cpi_raw") != ".")
        .with_columns(pl.col("cpi_raw").cast(pl.Float64).alias("cpi_index"))
        .select("date", "cpi_index")
        .sort("date")
    )

    daily_range = pl.DataFrame(
        {
            "date": pl.date_range(
                start=fetch_start,
                end=end_date,
                interval="1d",
                eager=True,
            )
        }
    )

    full_df = (
        daily_range.join(monthly, on="date", how="left")
        .with_columns(pl.col("cpi_index").interpolate())
        .with_columns(pl.col("cpi_index").fill_null(strategy="forward").fill_null(strategy="backward"))
    )
    
    # Calculate YOY change (comparing to 365 days ago)
    full_df = full_df.with_columns(
        ((pl.col("cpi_index") - pl.col("cpi_index").shift(365)) / pl.col("cpi_index").shift(365)).fill_nan(0.0).alias("cpi_yoy_change")
    )
    
    # Filter back to requested range
    final_df = full_df.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
    
    # Save cache
    os.makedirs("data", exist_ok=True)
    try:
        final_df.write_parquet(cache_path)
    except:
        pass
        
    return final_df


def get_cpi(start_date: str, end_date: str) -> pl.DataFrame:
    """Interface for feature_engineer.py to get daily CPI."""
    from datetime import datetime
    s_date = datetime.strptime(start_date, "%Y-%m-%d").date()
    e_date = datetime.strptime(end_date, "%Y-%m-%d").date()
    return fetch_cpi_daily(s_date, e_date)
