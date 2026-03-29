#!/usr/bin/env python3
"""Check M5 data coverage."""
import polars as pl
import os

# Load the long format sales data
data_dir = os.getenv("M5_DATA_DIR", "d:/Sem-8/DP/DP2/m5-forecasting-accuracy/data/raw")
sales_long = pl.read_csv(f"{data_dir}/sales_long_tmp.csv")

print(f"Sales data shape: {sales_long.shape}")
print(f"Columns: {sales_long.columns}")

# Get unique combos
combos = sales_long.select(["item_id", "store_id"]).unique()
print(f"\nUnique store-item combos in raw data: {combos.shape[0]}")

# Check store distribution
stores = sales_long.select("store_id").unique().sort()
print(f"Stores: {stores.shape[0]}")
print(stores.to_pandas()["store_id"].tolist())

# Check items
items = sales_long.select("item_id").n_unique()
print(f"Items: {items}")
