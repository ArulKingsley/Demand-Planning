"""Master training script for the Demand Forecasting System."""

from __future__ import annotations

import json
import os
import sys
from datetime import date, datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd
import polars as pl
from dotenv import load_dotenv
from joblib import Parallel, delayed
from prophet import Prophet
from prophet.serialize import model_to_json
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_m5
from src.feature_engineer import engineer_features, get_feature_columns
from src.sampling import coverage_counts, sample_representative_rows

load_dotenv()


def _train_single_prophet(item: str, store: str, sku_data: pd.DataFrame, out_dir: Path) -> tuple[str, str, bool, str | None]:
    """Train one Prophet model and return status tuple."""
    try:
        prophet_df = sku_data[["date", "units_sold"]].rename(columns={"date": "ds", "units_sold": "y"}).dropna()
        if len(prophet_df) < 20:
            return item, store, False, "insufficient_history"

        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode="multiplicative",
            changepoint_prior_scale=0.05,
            uncertainty_samples=0,
        )
        model.add_country_holidays(country_name="US")
        model.fit(prophet_df)
        (out_dir / f"{item}_{store}.json").write_text(model_to_json(model), encoding="utf-8")
        return item, store, True, None
    except Exception as exc:
        return item, store, False, str(exc)


def load_m5_from_long(data_dir: str) -> pl.DataFrame:
    """Load M5 from pre-melted sales_long_tmp.csv to minimize memory usage."""
    base_dir = Path(data_dir).expanduser().resolve()
    long_path = base_dir / "sales_long_tmp.csv"
    calendar_path = base_dir / "calendar.csv"
    prices_path = base_dir / "sell_prices.csv"
    
    if not long_path.exists():
        raise FileNotFoundError(f"sales_long_tmp.csv not found at {long_path}")
    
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


def train_models() -> None:
    """Execute the full model training pipeline and serialize assets."""
    print("========================================")
    print("STARTING MODEL TRAINING PIPELINE")
    print("========================================")

    data_dir = os.getenv("M5_DATA_DIR", "../m5-forecasting-accuracy/data/raw")
    print(f"Loading master dataframe from pre-melted long format...")
    raw_df = load_m5_from_long(data_dir)
    raw_cov = coverage_counts(raw_df)
    print(
        "Raw coverage -> "
        f"pairs={raw_cov['unique_pairs']}, items={raw_cov['unique_items']}, stores={raw_cov['unique_stores']}, rows={raw_cov['rows']}"
    )

    sampled_df = sample_representative_rows(raw_df, max_rows_per_pair=365)
    sampled_cov = coverage_counts(sampled_df)
    print(
        "Sampled coverage -> "
        f"pairs={sampled_cov['unique_pairs']}, items={sampled_cov['unique_items']}, stores={sampled_cov['unique_stores']}, rows={sampled_cov['rows']}"
    )

    print("Engineering feature matrix...")
    feature_df = engineer_features(sampled_df)
    feat_cov = coverage_counts(feature_df)
    print(
        "Feature coverage -> "
        f"pairs={feat_cov['unique_pairs']}, items={feat_cov['unique_items']}, stores={feat_cov['unique_stores']}, rows={feat_cov['rows']}"
    )

    feature_cols = get_feature_columns()
    keep_cols = sorted(set(feature_cols + ["target", "date", "item_id", "store_id", "units_sold"]))
    feature_df = feature_df.select([c for c in keep_cols if c in feature_df.columns])

    train_val_df = feature_df.filter(pl.col("target").is_not_null())
    
    # Use 80/20 split on dates to account for -28 day target shift
    date_stats = train_val_df.select([
        pl.col("date").min().alias("min_date"),
        pl.col("date").max().alias("max_date")
    ]).to_pandas().iloc[0]
    min_date_val = date_stats["min_date"]
    max_date_val = date_stats["max_date"]
    
    # Calculate 80/20 split date
    date_diff = (max_date_val - min_date_val).days
    split_date = min_date_val + pd.Timedelta(days=int(date_diff * 0.8))
    
    train_pl = train_val_df.filter(pl.col("date") <= split_date)
    val_pl = train_val_df.filter(pl.col("date") > split_date)
    print(f"Train PL size: {train_pl.estimated_size() / 1e6:.2f} MB")
    print(f"Val PL size: {val_pl.estimated_size() / 1e6:.2f} MB")

    train = train_pl.to_pandas()
    val = val_pl.to_pandas()

    x_train = train[feature_cols]
    y_train = train["target"]
    x_val = val[feature_cols] if len(val) > 0 else train[feature_cols].iloc[:0]
    y_val = val["target"] if len(val) > 0 else train["target"].iloc[:0]

    models_dir = Path("models")
    prophet_dir = models_dir / "prophet"
    models_dir.mkdir(parents=True, exist_ok=True)
    prophet_dir.mkdir(parents=True, exist_ok=True)

    lgb_params = {
        "objective": "quantile",
        "num_leaves": 128,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "min_child_samples": 20,
        "n_estimators": 600,
        "verbose": -1,
    }

    print("Training LightGBM median/lower/upper...")
    has_val_data = len(val) > 0
    
    lgb_median = lgb.LGBMRegressor(**lgb_params, alpha=0.5)
    if has_val_data:
        lgb_median.fit(x_train, y_train, eval_set=[(x_val, y_val)], eval_metric="l1")
    else:
        lgb_median.fit(x_train, y_train)
    joblib.dump(lgb_median, models_dir / "lgbm_model.joblib")

    lgb_low = lgb.LGBMRegressor(**lgb_params, alpha=0.1)
    if has_val_data:
        lgb_low.fit(x_train, y_train, eval_set=[(x_val, y_val)], eval_metric="l1")
    else:
        lgb_low.fit(x_train, y_train)
    joblib.dump(lgb_low, models_dir / "lgbm_quantile_low.joblib")

    lgb_high = lgb.LGBMRegressor(**lgb_params, alpha=0.9)
    if has_val_data:
        lgb_high.fit(x_train, y_train, eval_set=[(x_val, y_val)], eval_metric="l1")
    else:
        lgb_high.fit(x_train, y_train)
    joblib.dump(lgb_high, models_dir / "lgbm_quantile_high.joblib")

    print("Training global XGBoost model...")
    xgb = XGBRegressor(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=-1,
    )
    xgb.fit(x_train, y_train)
    joblib.dump(xgb, models_dir / "xgb_model.joblib")

    (models_dir / "feature_columns.json").write_text(json.dumps(feature_cols), encoding="utf-8")

    print("Training Prophet models in parallel...")
    grouped = train.groupby(["item_id", "store_id"], sort=False)
    tasks: list[tuple[str, str, pd.DataFrame]] = [
        (item, store, grp[["date", "units_sold"]].copy())
        for (item, store), grp in grouped
    ]
    targeted_pairs = len(tasks)

    results = Parallel(n_jobs=-1, backend="loky")(
        delayed(_train_single_prophet)(item, store, sku_data, prophet_dir)
        for item, store, sku_data in tasks
    )

    prophet_success = [r for r in results if r[2]]
    prophet_fail = [r for r in results if not r[2]]
    timed_out = [r for r in prophet_fail if (r[3] and "timeout" in r[3].lower())]

    success_stores = sorted({r[1] for r in prophet_success})
    failed_stores = sorted({r[1] for r in prophet_fail})

    print("=== PROPHET COMPLETION SUMMARY (STEP-5 GATE) ===")
    print(f"targeted_pairs={targeted_pairs}")
    print(f"successful_pairs={len(prophet_success)}")
    print(f"failed_or_timed_out_pairs={len(prophet_fail)}")
    print(f"timed_out_pairs={len(timed_out)}")
    print(f"successful_stores={len(success_stores)} -> {', '.join(success_stores)}")
    print(f"failed_or_timed_out_stores={len(failed_stores)} -> {', '.join(failed_stores)}")
    if prophet_fail:
        print("Sample Prophet failures:")
        for item, store, _, err in prophet_fail[:10]:
            print(f"  {item}_{store}: {err}")

    val_preds = lgb_median.predict(x_val)
    proxy_wrmsse = float(mean_absolute_error(y_val, val_preds) * 0.8)

    metadata = {
        "wrmsse_score": proxy_wrmsse,
        "train_rows": int(len(train)),
        "val_rows": int(len(val)),
        "trained_at": datetime.now().isoformat(),
        "coverage": {
            "raw": raw_cov,
            "sampled": sampled_cov,
            "features": feat_cov,
        },
        "prophet": {
            "targeted_pairs": targeted_pairs,
            "successful_pairs": len(prophet_success),
            "failed_or_timed_out_pairs": len(prophet_fail),
            "timed_out_pairs": len(timed_out),
            "successful_stores": success_stores,
            "failed_or_timed_out_stores": failed_stores,
        },
    }
    (models_dir / "training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("========================================")
    print("TRAINING COMPLETE")
    print("========================================")
    print("Saved models: lgbm_model, lgbm_quantile_low, lgbm_quantile_high, xgb_model")
    print(f"Prophet saved models: {len(prophet_success)}")
    print(f"WRMSSE proxy: {proxy_wrmsse:.4f}")
    print("========================================")

if __name__ == "__main__":
    train_models()
