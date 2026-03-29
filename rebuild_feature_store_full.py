#!/usr/bin/env python3
"""Rebuild feature store with FULL M5 coverage (all 30,490 combos)."""

import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

import polars as pl

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.feature_engineer import engineer_features, get_feature_columns
from src.feature_store import FeatureStore
from src.sampling import coverage_counts

load_dotenv()

def load_m5_full(data_dir: str) -> pl.DataFrame:
    """Load M5 from sales_train_validation.csv (FULL dataset, all 30,490 combos).
    
    This is the FULL M5 data in wide format:
    - Rows: 30,490 (one per item-store combo)
    - Columns: item metadata + d_1, d_2, ..., d_1919 (sales by day)
    
    We melt it to long format to match the training pipeline.
    """
    base_dir = Path(data_dir).expanduser().resolve()
    sales_path = base_dir / "sales_train_validation.csv"
    calendar_path = base_dir / "calendar.csv"
    prices_path = base_dir / "sell_prices.csv"
    
    if not sales_path.exists():
        raise FileNotFoundError(f"sales_train_validation.csv not found at {sales_path}")
    
    print(f"Loading sales_train_validation.csv (FULL M5 dataset)...")
    sales_df = pl.read_csv(str(sales_path))
    print(f"Loaded shape: {sales_df.shape}")
    
    # Melt wide format to long format
    # Keep id, item_id, dept_id, cat_id, store_id, state_id columns
    # Melt all d_X columns into (d, sales) pairs
    id_cols = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    day_cols = [c for c in sales_df.columns if c.startswith('d_')]
    
    print(f"Melting {len(day_cols)} day columns...")
    sales_long = sales_df.melt(
        id_vars=id_cols,
        value_vars=day_cols,
        variable_name='d',
        value_name='sales'
    ).rename({'sales': 'units_sold'})
    
    print(f"Melted shape: {sales_long.shape}")
    
    # Load calendar and prices
    calendar_lf = pl.scan_csv(str(calendar_path)).with_columns(
        pl.col("date").str.strptime(pl.Date, "%Y-%m-%d", strict=False),
        pl.col("event_name_1").is_not_null().alias("has_event_1"),
        pl.col("event_name_2").is_not_null().alias("has_event_2"),
    )
    prices_lf = pl.scan_csv(str(prices_path))
    
    # Join lazily
    joined = (
        sales_long.lazy()
        .join(calendar_lf, on="d", how="left")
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


def build_full_feature_store():
    """Batch job to build feature store with ALL 30,490 M5 combos (all states)."""
    load_dotenv()
    print("\n" + "="*70)
    print("REBUILDING FEATURE STORE WITH FULL M5 COVERAGE")
    print("="*70 + "\n")
    
    start_time = time.time()
    
    data_dir = os.getenv("M5_DATA_DIR", "d:/Sem-8/DP/DP2/m5-forecasting-accuracy/data/raw")
    print(f"Data directory: {data_dir}\n")
    
    # Load FULL M5 data
    print("[1/4] Loading FULL M5 dataset (sales_train_validation.csv)...")
    df = load_m5_full(data_dir)
    raw_cov = coverage_counts(df)
    print(f"  Loaded {len(df):,} rows of sales data")
    print(f"  Coverage -> pairs={raw_cov['unique_pairs']:,}, items={raw_cov['unique_items']:,}, stores={raw_cov['unique_stores']:,}\n")
    
    # NO SAMPLING - use all rows to preserve temporal history for lag features
    print("[2/4] Preparing data (using ALL history, no sampling)...")
    featured_df = engineer_features(df) 
    print(f"  Engineered {len(featured_df.columns)} features\n")

    feat_cov = coverage_counts(featured_df)
    print(f"  Feature coverage -> pairs={feat_cov['unique_pairs']:,}, items={feat_cov['unique_items']:,}, stores={feat_cov['unique_stores']:,}\n")
    
    # Save to feature store
    print("[3/4] Saving feature store...")
    store = FeatureStore(store_dir=os.path.join(os.getcwd(), "data", "feature_store"))
    store.save_features(featured_df)
    print(f"  Saved to: {store.offline_features_path}\n")
    
    # Verify
    print("[4/4] Verifying feature store...")
    verify_df = pl.read_parquet(store.offline_features_path)
    verify_cov = coverage_counts(verify_df)
    print(f"  Verified -> pairs={verify_cov['unique_pairs']:,}, items={verify_cov['unique_items']:,}, stores={verify_cov['unique_stores']:,}\n")
    
    elapsed = time.time() - start_time
    print("\n" + "="*70)
    print(f"SUCCESS: Feature Store rebuilt in {elapsed:.1f} seconds")
    print("="*70)
    print(f"\nFeature store now has:")
    print(f"  ✓ {verify_cov['unique_pairs']:,} unique store-item combos (was 2,000)")
    print(f"  ✓ {verify_cov['unique_items']:,} unique items")
    print(f"  ✓ {verify_cov['unique_stores']:,} unique stores (CA, TX, WI)")
    print(f"  ✓ {len(featured_df.columns)} feature columns")
    print(f"\nDriver Explorer will now work for ALL store-item combos!")


if __name__ == "__main__":
    build_full_feature_store()
