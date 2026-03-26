"""US federal and state holiday calendar integration."""

from __future__ import annotations

from datetime import date

import holidays
import polars as pl


DEFAULT_STATES: tuple[str, ...] = ("CA", "TX", "WI")


def build_us_holiday_calendar(start_date: date, end_date: date, states: tuple[str, ...] = DEFAULT_STATES) -> pl.DataFrame:
    """Build a holiday calendar with federal and state-specific rows.

    Args:
        start_date: Inclusive start date.
        end_date: Inclusive end date.
        states: State codes to include for state-level holidays.

    Returns:
        DataFrame with columns: date, holiday_name, is_federal, state.
    """
    years: list[int] = list(range(start_date.year, end_date.year + 1))

    federal_cal = holidays.US(years=years)
    rows: list[dict[str, object]] = []

    for holiday_date, holiday_name in federal_cal.items():
        if start_date <= holiday_date <= end_date:
            rows.append(
                {
                    "date": holiday_date,
                    "holiday_name": str(holiday_name),
                    "is_federal": 1,
                    "state": "US",
                }
            )

    for state in states:
        state_code: str = state.upper()
        state_cal = holidays.US(years=years, state=state_code)
        for holiday_date, holiday_name in state_cal.items():
            if start_date <= holiday_date <= end_date:
                rows.append(
                    {
                        "date": holiday_date,
                        "holiday_name": str(holiday_name),
                        "is_federal": 0,
                        "state": state_code,
                    }
                )

    if not rows:
        return pl.DataFrame(
            schema={
                "date": pl.Date,
                "holiday_name": pl.Utf8,
                "is_federal": pl.Int8,
                "state": pl.Utf8,
            }
        )

    return (
        pl.DataFrame(rows)
        .with_columns(
            pl.col("date").cast(pl.Date),
            pl.col("is_federal").cast(pl.Int8),
        )
        .sort(["date", "state", "holiday_name"])
        .unique(subset=["date", "holiday_name", "state"], keep="first")
    )


def get_holidays(state: str) -> dict[str, str]:
    """Interface for feature_engineer.py to get holiday mapping.
    
    Returns: {date_str: holiday_name}
    """
    from datetime import date
    # M5 range: 2011 to 2016
    df = build_us_holiday_calendar(date(2011, 1, 1), date(2016, 12, 31), states=(state,))
    # Filter to only this state or federal
    h_map = {}
    for row in df.filter((pl.col("state") == state) | (pl.col("state") == "US")).to_dicts():
        h_map[row["date"].strftime("%Y-%m-%d")] = row["holiday_name"]
    return h_map
