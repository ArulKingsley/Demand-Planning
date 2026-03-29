#!/usr/bin/env python3
"""Check what's in the feature store."""
import polars as pl
from pathlib import Path

# Load feature store
fs_path = Path("data/feature_store/historical_features.parquet")
if fs_path.exists():
    df = pl.read_parquet(fs_path)
    print(f"Feature store shape: {df.shape}")
    print(f"\nColumns ({len(df.columns)}):")
    for col in sorted(df.columns):
        print(f"  - {col}")
    
    # Show first few rows
    print(f"\nFirst row:")
    print(df.head(1))
    
    # Count unique store/item combos
    if 'item_id' in df.columns and 'store_id' in df.columns:
        combos = df.select(['item_id', 'store_id']).unique()
        print(f"\nUnique store/item combos: {combos.shape[0]}")
        print(f"Sample combos:")
        print(combos.head(10))
else:
    print(f"Feature store not found at {fs_path}")
