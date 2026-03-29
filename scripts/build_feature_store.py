"""Materialize features offline to speed up online inference."""
import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

import polars as pl

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.feature_engineer import engineer_features
from src.feature_store import FeatureStore
from src.sampling import coverage_counts, sample_representative_rows


EXPECTED_M5_UNIQUE_PAIRS = 30_490

_SALES_ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def _resolve_sales_path(base_dir: Path) -> Path:
    eval_path = base_dir / "sales_train_evaluation.csv"
    val_path = base_dir / "sales_train_validation.csv"
    return eval_path if eval_path.exists() else val_path


def _long_pair_coverage(long_path: Path) -> int:
    cov = (
        pl.scan_csv(str(long_path))
        .select(["item_id", "store_id"])
        .unique()
        .select(pl.len().alias("pairs"))
        .collect()
        .item()
    )
    return int(cov)

def load_m5_from_long(data_dir: str) -> pl.DataFrame:
    """Load M5 from pre-melted sales_long_tmp.csv when coverage is full."""
    base_dir = Path(data_dir).expanduser().resolve()
    long_path = base_dir / "sales_long_tmp.csv"
    calendar_path = base_dir / "calendar.csv"
    prices_path = base_dir / "sell_prices.csv"
    
    if not long_path.exists():
        raise FileNotFoundError(f"sales_long_tmp.csv not found at {long_path}")

    pair_cov = _long_pair_coverage(long_path)
    if pair_cov < EXPECTED_M5_UNIQUE_PAIRS:
        raise RuntimeError(
            f"sales_long_tmp.csv coverage too small ({pair_cov} pairs)."
        )
    
    # Load long format sales with limited columns for memory efficiency
    sales_lf = pl.scan_csv(str(long_path)).select(["item_id", "store_id", "d", "sales", "dept_id", "cat_id", "state_id", "id"]).rename({"sales": "units_sold"})
    calendar_lf = pl.scan_csv(str(calendar_path)).with_columns(
        pl.col("date").str.strptime(pl.Date, "%Y-%m-%d", strict=False),
        pl.col("event_name_1").is_not_null().alias("has_event_1"),
        pl.col("event_name_2").is_not_null().alias("has_event_2"),
    )
    prices_lf = pl.scan_csv(str(prices_path))
    
    # Join lazily
    joined = (
        sales_lf.join(calendar_lf, on="d", how="left")
        .join(prices_lf, on=["store_id", "item_id", "wm_yr_wk"], how="left")
        .with_columns(
            pl.when(pl.col("state_id") == "CA")
            .then(pl.col("snap_CA"))
            .when(pl.col("state_id") == "TX")
            .then(pl.col("snap_TX"))
            .when(pl.col("state_id") == "WI")
            .then(pl.col("snap_WI"))
            .otherwise(0)
            .cast(pl.Int8)
            .alias("snap_flag"),
            (pl.col("has_event_1") | pl.col("has_event_2")).cast(pl.Int8).alias("is_holiday_or_event"),
        )
    )
    
    # Collect with streaming to minimize peak memory
    return joined.collect(engine="streaming")


def load_m5_from_wide_capped(data_dir: str, max_rows_per_pair: int = 365) -> pl.DataFrame:
    """Load M5 wide file and keep latest N rows per pair before materialization."""
    base_dir = Path(data_dir).expanduser().resolve()
    sales_path = _resolve_sales_path(base_dir)
    calendar_path = base_dir / "calendar.csv"
    prices_path = base_dir / "sell_prices.csv"

    if not sales_path.exists():
        raise FileNotFoundError(f"sales file not found at {sales_path}")

    sales_scan = pl.scan_csv(str(sales_path))
    day_columns = [c for c in sales_scan.collect_schema().names() if c.startswith("d_")]
    if not day_columns:
        raise RuntimeError("No d_* day columns found in wide sales file")

    sales_lf = (
        sales_scan.melt(
            id_vars=_SALES_ID_COLS,
            value_vars=day_columns,
            variable_name="d",
            value_name="units_sold",
        )
        .with_columns(
            pl.col("d").str.replace("d_", "").cast(pl.Int32).alias("d_num")
        )
        .with_columns(
            pl.max("d_num").over(["item_id", "store_id"]).alias("_max_d_num")
        )
        .filter(pl.col("d_num") > (pl.col("_max_d_num") - max_rows_per_pair))
        .drop(["d_num", "_max_d_num"])
    )

    calendar_lf = pl.scan_csv(str(calendar_path)).with_columns(
        pl.col("date").str.strptime(pl.Date, "%Y-%m-%d", strict=False),
        pl.col("event_name_1").is_not_null().alias("has_event_1"),
        pl.col("event_name_2").is_not_null().alias("has_event_2"),
    )
    prices_lf = pl.scan_csv(str(prices_path))

    joined = (
        sales_lf.join(calendar_lf, on="d", how="left")
        .join(prices_lf, on=["store_id", "item_id", "wm_yr_wk"], how="left")
        .with_columns(
            pl.when(pl.col("state_id") == "CA")
            .then(pl.col("snap_CA"))
            .when(pl.col("state_id") == "TX")
            .then(pl.col("snap_TX"))
            .when(pl.col("state_id") == "WI")
            .then(pl.col("snap_WI"))
            .otherwise(0)
            .cast(pl.Int8)
            .alias("snap_flag"),
            (pl.col("has_event_1") | pl.col("has_event_2")).cast(pl.Int8).alias("is_holiday_or_event"),
        )
    )
    return joined.collect(engine="streaming")


def load_m5_for_feature_store(data_dir: str, max_rows_per_pair: int) -> pl.DataFrame:
    """Load full-coverage source, preferring long source when valid."""
    try:
        print("Attempting source: sales_long_tmp.csv")
        return load_m5_from_long(data_dir)
    except Exception as exc:
        print(f"sales_long_tmp.csv unusable: {exc}")
        print("Falling back to wide sales source with per-pair cap...")
        return load_m5_from_wide_capped(data_dir, max_rows_per_pair=max_rows_per_pair)

def build_store():
    """Batch job to pre-compute all lags, rolling metrics, and calendar features."""
    load_dotenv()
    print("=== INITIALIZING FEATURE STORE BUILD ===")
    start_time = time.time()
    max_rows_per_pair = int(os.getenv("FEATURE_STORE_MAX_ROWS_PER_PAIR", "120"))
    
    data_dir = os.getenv("M5_DATA_DIR", "../m5-forecasting-accuracy/data/raw")
    print("Loading M5 data with full-coverage guardrails...")
    print(f"Per-pair row cap: {max_rows_per_pair}")
    df = load_m5_for_feature_store(data_dir, max_rows_per_pair=max_rows_per_pair)
    raw_cov = coverage_counts(df)
    print(f"Loaded {len(df)} rows of raw sales data.")
    print(
        "Raw coverage -> "
        f"pairs={raw_cov['unique_pairs']}, items={raw_cov['unique_items']}, stores={raw_cov['unique_stores']}"
    )

    sampled_df = sample_representative_rows(df, max_rows_per_pair=max_rows_per_pair)
    sampled_cov = coverage_counts(sampled_df)
    print(
        "Sampled coverage -> "
        f"pairs={sampled_cov['unique_pairs']}, items={sampled_cov['unique_items']}, stores={sampled_cov['unique_stores']}, rows={sampled_cov['rows']}"
    )

    # Guardrail: sampling must preserve all unique item-store pairs.
    if sampled_cov["unique_pairs"] != raw_cov["unique_pairs"]:
        print(
            "WARNING: Sampling dropped pairs; switching to full raw dataset for feature build. "
            f"raw_pairs={raw_cov['unique_pairs']}, sampled_pairs={sampled_cov['unique_pairs']}"
        )
        sampled_df = df
        sampled_cov = raw_cov
    
    print("Engineeing global features (this may take a moment)...")
    featured_df = engineer_features(sampled_df)
    print(f"Engineered {len(featured_df.columns)} features.")

    feat_cov = coverage_counts(featured_df)
    print(
        "Feature coverage -> "
        f"pairs={feat_cov['unique_pairs']}, items={feat_cov['unique_items']}, stores={feat_cov['unique_stores']}, rows={feat_cov['rows']}"
    )

    # Hard verification gate for full M5 coverage.
    if feat_cov["unique_pairs"] < EXPECTED_M5_UNIQUE_PAIRS:
        raise RuntimeError(
            "Feature Store coverage incomplete: "
            f"expected at least {EXPECTED_M5_UNIQUE_PAIRS} pairs, got {feat_cov['unique_pairs']}"
        )
    print(
        "Coverage check passed -> "
        f"unique_pairs={feat_cov['unique_pairs']} (expected >= {EXPECTED_M5_UNIQUE_PAIRS})"
    )
    
    project_root = Path(__file__).resolve().parents[1]
    store = FeatureStore(store_dir=str(project_root / "data" / "feature_store"))
    store.save_features(featured_df)
    
    print(f"SUCCESS: Feature Store built in {time.time() - start_time:.2f} seconds.")
    print(f"Offline cache saved to: {store.offline_features_path}")

if __name__ == "__main__":
    build_store()
