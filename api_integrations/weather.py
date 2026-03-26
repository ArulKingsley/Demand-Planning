"""Open-Meteo weather integration for M5 states."""

from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass
from datetime import date
from typing import Iterable

import httpx
import polars as pl


OPEN_METEO_ARCHIVE_URL: str = "https://archive-api.open-meteo.com/v1/archive"

# Approximate geographic centers for the 3 M5 states
STATE_COORDS: dict[str, tuple[float, float]] = {
    "CA": (36.7783, -119.4179),
    "TX": (31.9686, -99.9018),
    "WI": (43.7844, -88.7879),
}


@dataclass(frozen=True)
class WeatherRequest:
    """Parameters for weather retrieval."""

    start_date: date
    end_date: date
    states: Iterable[str] = ("CA", "TX", "WI")


class WeatherClient:
    """Fetches historical weather (daily mean temp & precipitation) from Open-Meteo.
    
    Open-Meteo is completely free for non-commercial use and requires no API key.
    """

    def __init__(self, timeout_seconds: float = 30.0) -> None:
        """Initialize HTTP settings for Open-Meteo requests."""
        self.timeout_seconds: float = timeout_seconds

    def fetch(self, request: WeatherRequest) -> pl.DataFrame:
        """Fetch weather for configured states and return a tidy DataFrame with caching."""
        cache_path = Path("data/weather_cache.parquet")
        if cache_path.exists():
            try:
                cache_df = pl.read_parquet(cache_path)
                # Simple cache check: does it cover the requested range?
                if cache_df["date"].min() <= request.start_date and cache_df["date"].max() >= request.end_date:
                    return cache_df.filter((pl.col("date") >= request.start_date) & (pl.col("date") <= request.end_date))
            except:
                pass

        frames: list[pl.DataFrame] = []
        
        with httpx.Client(timeout=self.timeout_seconds) as client:
            for state in request.states:
                state_code: str = state.upper()
                if state_code not in STATE_COORDS:
                    continue
                
                latitude, longitude = STATE_COORDS[state_code]
                params: dict[str, str | float] = {
                    "latitude": latitude,
                    "longitude": longitude,
                    "start_date": request.start_date.isoformat(),
                    "end_date": request.end_date.isoformat(),
                    "daily": "temperature_2m_mean,precipitation_sum",
                    "timezone": "UTC",
                }
                
                response = client.get(OPEN_METEO_ARCHIVE_URL, params=params)
                response.raise_for_status()
                payload: dict = response.json()
                
                daily: dict = payload.get("daily", {})

                frame = pl.DataFrame(
                    {
                        "date": daily.get("time", []),
                        "temperature_2m_mean": daily.get("temperature_2m_mean", []),
                        "precipitation_sum": daily.get("precipitation_sum", []),
                        "state_id": [state_code] * len(daily.get("time", [])),
                    }
                ).with_columns(pl.col("date").str.strptime(pl.Date, "%Y-%m-%d", strict=False))
                
                frames.append(frame)

        if not frames:
            return pl.DataFrame(
                schema={
                    "date": pl.Date,
                    "temperature_2m_mean": pl.Float64,
                    "precipitation_sum": pl.Float64,
                    "state_id": pl.Utf8,
                }
            )

        final_df = pl.concat(frames, how="vertical")
        
        # Save cache
        os.makedirs("data", exist_ok=True)
        try:
            final_df.write_parquet(cache_path)
        except:
            pass
            
        return final_df


def fetch_weather(start_date: date, end_date: date) -> pl.DataFrame:
    """Convenience wrapper for default M5 state weather pull."""
    request = WeatherRequest(start_date=start_date, end_date=end_date)
    return WeatherClient().fetch(request)


def get_weather(state: str, start_date: str, end_date: str) -> pl.DataFrame:
    """Interface for feature_engineer.py to get weather for a single state."""
    from datetime import datetime
    s_date = datetime.strptime(start_date, "%Y-%m-%d").date()
    e_date = datetime.strptime(end_date, "%Y-%m-%d").date()
    request = WeatherRequest(start_date=s_date, end_date=e_date, states=(state,))
    return WeatherClient().fetch(request)
