#!/usr/bin/env python3
"""Check what M5 data is actually available."""
import polars as pl
import os
from pathlib import Path

data_dir = Path("d:/Sem-8/DP/DP2/m5-forecasting-accuracy/data/raw")

files = {
    "calendar.csv": pl.read_csv(data_dir / "calendar.csv"),
    "sales_train_validation.csv": pl.read_csv(data_dir / "sales_train_validation.csv"),
    "sell_prices.csv": pl.read_csv(data_dir / "sell_prices.csv"),    
}

print("=== M5 DATASET ANALYSIS ===\n")

for name, df in files.items():
    print(f"{name}: shape {df.shape}")
    print(f"  Columns: {df.columns}\n")

# Check M5 structure
print("=== FULL M5 STRUCTURE ===")
sales_train = pl.read_csv(data_dir / "sales_train_validation.csv")
print(f"\nSales Train Validation shape: {sales_train.shape}")
print(f"First row:\n{sales_train.head(1)}")

# Sales Train is in wide format - need to melt
# Each row is an item, columns are d_1, d_2, ..., d_NNNN
# Need to figure out how many unique items and stores
col_d = [c for c in sales_train.columns if c.startswith("d_")]
print(f"\nDays of data: {len(col_d)}")

print(f"\n Unique combinations from sales_train:")
# The structure includes columns like 'id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id', d_1, d_2, ...
id_cols = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
print(f"  Items:  {sales_train['item_id'].n_unique()}")
print(f"  Stores: {sales_train['store_id'].n_unique()}")
print(f"  Unique item-store combos: {sales_train[['item_id', 'store_id']].unique().shape[0]}")
