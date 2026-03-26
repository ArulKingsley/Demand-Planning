"""Data loading utilities for the M5 forecasting dataset."""

from __future__ import annotations

import os
from pathlib import Path

import polars as pl


class M5DataError(Exception):
    """Raised when M5 dataset files are missing or malformed."""


_SALES_FILE_EVAL = "sales_train_evaluation.csv"
_SALES_FILE_VAL = "sales_train_validation.csv"
_CALENDAR_FILE = "calendar.csv"
_PRICES_FILE = "sell_prices.csv"

_SALES_ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]

# A subset of calendar/price columns we actually need for the model
_REQUIRED_CALENDAR_COLS = {
    "d",
    "date",
    "wm_yr_wk",
    "snap_CA",
    "snap_TX",
    "snap_WI",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
}

_REQUIRED_PRICE_COLS = {"store_id", "item_id", "wm_yr_wk", "sell_price"}


def _resolve_paths(data_dir: str) -> dict[str, Path]:
    """Resolve absolute paths for required M5 raw files."""
    base_dir = Path(data_dir).expanduser().resolve()
    # Prefer evaluation file if it exists, otherwise fallback to validation
    sales_path = base_dir / _SALES_FILE_EVAL
    if not sales_path.exists():
        sales_path = base_dir / _SALES_FILE_VAL
        
    return {
        "sales": sales_path,
        _CALENDAR_FILE: base_dir / _CALENDAR_FILE,
        _PRICES_FILE: base_dir / _PRICES_FILE,
    }


def _validate_required_files(paths: dict[str, Path], data_dir: str) -> None:
    """Validate that input directory exists and required M5 files are present."""
    base_dir = Path(data_dir).expanduser().resolve()
    if not base_dir.exists() or not base_dir.is_dir():
        raise M5DataError(f"Data directory does not exist or is not a directory: {base_dir}")

    missing_files = [name for name, path in paths.items() if not path.exists() and name != "sales"]
    if missing_files:
        missing = ", ".join(sorted(missing_files))
        raise M5DataError(f"Missing required file(s): {missing}")


def _get_sales_day_columns(sales_lf: pl.LazyFrame) -> list[str]:
    """Return all daily sales columns matching the d_* naming pattern."""
    schema_names = sales_lf.collect_schema().names()
    day_columns = [name for name in schema_names if name.startswith("d_")]
    if not day_columns:
        raise M5DataError("No daily sales columns found in sales file (expected columns starting with d_)")
    return day_columns


def load_m5(data_dir: str) -> pl.DataFrame:
    """Load and enrich M5 raw files into a single long-format Polars DataFrame.

    The output contains daily sales records with calendar and price attributes.
    Processing is performed lazily and materialized only at the end to conserve memory.
    If DEV_MODE=true is in the environment, it filters to 1 state (CA) to prevent OOM.

    Args:
        data_dir: Directory containing calendar.csv, sales_train_validation.csv,
            and sell_prices.csv.

    Returns:
        A Polars DataFrame with sales melted to long format and enriched features.

    Raises:
        M5DataError: If required files/columns are missing or data cannot be loaded.
    """
    paths = _resolve_paths(data_dir)
    _validate_required_files(paths, data_dir)

    try:
        # 1. Scan the CSVs lazily so we don't load 450MB+ into RAM at once
        sales_lf = pl.scan_csv(str(paths["sales"]))
        calendar_lf = pl.scan_csv(str(paths[_CALENDAR_FILE]))
        prices_lf = pl.scan_csv(str(paths[_PRICES_FILE]))

        # Dev mode check to prevent 57M-row OOM crashes during development
        if os.getenv("DEV_MODE", "false").lower() == "true":
            # Further limit to a single store and last 2 years of data to ensure local training finishes
            sales_lf = sales_lf.filter(pl.col("store_id") == "CA_1")

        # 2. Extract day columns (d_1, d_2, etc.) for melting
        day_columns = _get_sales_day_columns(sales_lf)

        # 3. BOSS MECHANIC: The Wide-to-Long Melt
        # Transforms (item, store, d_1, d_2...) into (item, store, date_id, units_sold)
        sales_long_lf = sales_lf.melt(
            id_vars=_SALES_ID_COLS,
            value_vars=day_columns,
            variable_name="d",
            value_name="units_sold",
        )

        # 4. Process Calendar (parse dates, create holiday flags)
        calendar_features_lf = calendar_lf.with_columns(
            pl.col("date").str.strptime(pl.Date, strict=False),
            (
                pl.col("event_name_1").is_not_null()
                | pl.col("event_type_1").is_not_null()
                | pl.col("event_name_2").is_not_null()
                | pl.col("event_type_2").is_not_null()
            )
            .cast(pl.Int8)
            .alias("is_holiday_or_event"),
        )

        # 5. Join Sales, Calendar, and Prices together lazily
        joined_lf = (
            sales_long_lf.join(calendar_features_lf, on="d", how="left")
            .join(
                prices_lf,
                on=["store_id", "item_id", "wm_yr_wk"],
                how="left",
            )
            # 6. Extract the correct SNAP (food stamp) flag for the record's state
            .with_columns(
                pl.when(pl.col("state_id") == "CA")
                .then(pl.col("snap_CA"))
                .when(pl.col("state_id") == "TX")
                .then(pl.col("snap_TX"))
                .when(pl.col("state_id") == "WI")
                .then(pl.col("snap_WI"))
                .otherwise(pl.lit(0))
                .cast(pl.Int8)
                .alias("snap_flag"),
                pl.col("units_sold").fill_null(0).alias("units_sold")
            )
        )

        # 6. Apply date filtering for DEV_MODE if needed
        if os.getenv("DEV_MODE", "false").lower() == "true":
            from datetime import date
            joined_lf = joined_lf.filter(pl.col("date") >= date(2014, 1, 1))

        # 7. Execute the graph and pull into memory
        return joined_lf.collect(streaming=True)

    except M5DataError:
        raise
    except Exception as exc:
        raise M5DataError(f"Failed to load M5 dataset from {data_dir}: {exc}") from exc
