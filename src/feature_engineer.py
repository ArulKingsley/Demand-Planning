"""Feature engineering pipeline for M5 demand forecasting."""

from __future__ import annotations

from datetime import datetime
import polars as pl

from api_integrations.weather import get_weather
from api_integrations.fred_cpi import get_cpi
from api_integrations.holidays import get_holidays

def engineer_features(df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """Add all ML features. Returns DataFrame with feature columns + target.
    Must follow the exact Phase 2 checklist sequence.
    """
    frame = df.lazy() if isinstance(df, pl.DataFrame) else df
    
    # Needs to be sorted by date within each SKU group first.
    frame = frame.sort(["item_id", "store_id", "date"])

    # 1. LAG FEATURES
    frame = frame.with_columns([
        pl.col("units_sold").shift(7).over(["item_id", "store_id"]).alias("lag_7"),
        pl.col("units_sold").shift(14).over(["item_id", "store_id"]).alias("lag_14"),
        pl.col("units_sold").shift(28).over(["item_id", "store_id"]).alias("lag_28"),
        pl.col("units_sold").shift(56).over(["item_id", "store_id"]).alias("lag_56"),
    ])

    # 2. ROLLING STATISTICS
    frame = frame.with_columns([
        pl.col("units_sold").shift(1).rolling_mean(7).over(["item_id", "store_id"]).alias("rolling_mean_7"),
        pl.col("units_sold").shift(1).rolling_mean(28).over(["item_id", "store_id"]).alias("rolling_mean_28"),
        pl.col("units_sold").shift(1).rolling_std(7).over(["item_id", "store_id"]).alias("rolling_std_7"),
        pl.col("units_sold").shift(1).rolling_std(28).over(["item_id", "store_id"]).alias("rolling_std_28"),
        pl.col("units_sold").shift(1).rolling_max(7).over(["item_id", "store_id"]).alias("rolling_max_7"),
        pl.col("units_sold").shift(1).rolling_min(7).over(["item_id", "store_id"]).alias("rolling_min_7"),
    ])

    # 3. CALENDAR FEATURES
    frame = frame.with_columns([
        pl.col("date").dt.weekday().alias("day_of_week") - 1, # polars 1=mon, 7=sun -> 0-6
        pl.col("date").dt.day().alias("day_of_month"),
        pl.col("date").dt.week().alias("week_of_year"),
        pl.col("date").dt.month().alias("month"),
        pl.col("date").dt.year().alias("year"),
        pl.col("date").dt.quarter().alias("quarter"),
    ]).with_columns([
        (pl.col("day_of_week") >= 5).cast(pl.Int8).alias("is_weekend"),
        (pl.col("day_of_month") <= 3).cast(pl.Int8).alias("is_month_start"),
        (pl.col("day_of_month") >= 28).cast(pl.Int8).alias("is_month_end"),
    ])

    # Resolving lazyframe to dataframe to do the heavy external JOINs natively
    res_df = frame.collect(streaming=True)

    # 4. EXTERNAL API FEATURES (Holiday, Weather, CPI)
    start_date = res_df["date"].min().strftime("%Y-%m-%d") if len(res_df) > 0 else "2011-01-29"
    end_date = res_df["date"].max().strftime("%Y-%m-%d")  if len(res_df) > 0 else "2016-06-19"

    # Weather
    weather_df = pl.DataFrame()
    for st in ["CA", "TX", "WI"]:
        try:
            w = get_weather(st, start_date, end_date)
            w = w.with_columns(pl.lit(st).alias("state_id"))
            weather_df = pl.concat([weather_df, w]) if len(weather_df) > 0 else w
        except:
            pass

    if "date" in weather_df.columns:
        weather_df = weather_df.with_columns(
            pl.col("date").cast(pl.Utf8).str.strptime(pl.Date, strict=False)
        )
        res_df = res_df.join(weather_df, on=["state_id", "date"], how="left")
    else:
        res_df = res_df.with_columns(pl.lit(0).alias("temperature_2m_mean"), pl.lit(0).alias("precipitation_sum"))

    res_df = res_df.with_columns(
        ((pl.col("temperature_2m_mean") > 95.0) | (pl.col("precipitation_sum") > 1.0)).cast(pl.Int8).alias("is_extreme_weather")
    )

    # CPI
    try:
        cpi = get_cpi(start_date, end_date)
        cpi = cpi.with_columns(pl.col("date").cast(pl.Utf8).str.strptime(pl.Date, strict=False))
        res_df = res_df.join(cpi, on="date", how="left")
    except:
        res_df = res_df.with_columns(pl.lit(1.0).alias("cpi_index"), pl.lit(0.0).alias("cpi_yoy_change"))

    # Holidays
    holidays_ca = get_holidays("CA")
    holidays_tx = get_holidays("TX")
    holidays_wi = get_holidays("WI")
    
    # Pre-calculate all holiday dates for distance features
    all_h_dates = sorted([datetime.strptime(d, "%Y-%m-%d").date() for d in set(list(holidays_ca.keys()) + list(holidays_tx.keys()) + list(holidays_wi.keys()))])

    def get_holiday_features(df_row):
        st = df_row["state_id"]
        dt = df_row["date"]
        dt_str = dt.strftime("%Y-%m-%d")
        
        # US holiday lookup (approximated as present in all state maps)
        is_us = 1 if dt_str in holidays_ca and dt_str in holidays_tx and dt_str in holidays_wi else 0
        
        # State holiday lookup
        h_map = holidays_ca if st == "CA" else (holidays_tx if st == "TX" else holidays_wi)
        is_state = 1 if dt_str in h_map else 0
        
        # Distances
        past = [d for d in all_h_dates if d <= dt]
        fut = [d for d in all_h_dates if d > dt]
        d_past = (dt - past[-1]).days if past else 365
        d_fut = (fut[0] - dt).days if fut else 365
        
        return is_us, is_state, d_fut, d_past

    # Apply via struct for performance in Polars
    res_df = res_df.with_columns(
        pl.struct(["state_id", "date"]).map_elements(
            lambda x: get_holiday_features(x),
            return_dtype=pl.List(pl.Int64)
        ).alias("h_features")
    ).with_columns([
        pl.col("h_features").list.get(0).cast(pl.Int8).alias("is_us_holiday"),
        pl.col("h_features").list.get(1).cast(pl.Int8).alias("is_state_holiday"),
        pl.col("h_features").list.get(2).cast(pl.Int32).alias("days_to_next_holiday"),
        pl.col("h_features").list.get(3).cast(pl.Int32).alias("days_from_last_holiday"),
    ]).drop("h_features")


    # 5. PRICE FEATURES
    cat_price = res_df.group_by(["cat_id", "wm_yr_wk"]).agg(pl.col("sell_price").mean().alias("cat_mean_price"))
    dept_price = res_df.group_by(["dept_id", "wm_yr_wk"]).agg(pl.col("sell_price").mean().alias("dept_mean_price"))
    
    res_df = res_df.join(cat_price, on=["cat_id", "wm_yr_wk"], how="left").join(dept_price, on=["dept_id", "wm_yr_wk"], how="left")
    
    res_df = res_df.sort(["item_id", "store_id", "date"]).with_columns([
        ((pl.col("sell_price") - pl.col("sell_price").shift(1).over(["item_id", "store_id"])) / pl.col("sell_price").shift(1).over(["item_id", "store_id"])).fill_nan(0.0).alias("price_change_pct"),
        (pl.col("sell_price") / pl.col("cat_mean_price")).fill_nan(1.0).alias("price_vs_cat_mean"),
        (pl.col("sell_price") / pl.col("dept_mean_price")).fill_nan(1.0).alias("price_vs_dept_mean"),
    ])

    # 6. EVENT FEATURES
    res_df = res_df.with_columns([
        pl.col("event_name_1").is_not_null().cast(pl.Int8).alias("has_event"),
        pl.col("event_type_1").cast(pl.Categorical).to_physical().fill_null(0).alias("event_type_encoded"),
    ])

    # 7. TARGET VARIABLE (Shifted -28)
    res_df = res_df.with_columns([
        pl.col("units_sold").shift(-28).over(["item_id", "store_id"]).alias("target")
    ])

    # 8. DROP ROWS WHERE ALL LAGS ARE NULL
    res_df = res_df.filter(
        pl.col("lag_7").is_not_null() | pl.col("lag_14").is_not_null() | pl.col("lag_28").is_not_null() | pl.col("lag_56").is_not_null()
    )

    # 9. DOWNCAST TO FLOAT32 TO SAVE MEMORY
    res_df = res_df.with_columns([
        pl.col(pl.Float64).cast(pl.Float32)
    ])

    return res_df

def get_feature_columns() -> list[str]:
    """Return the exact list of columns used as model input."""
    return [
        "lag_7", "lag_14", "lag_28", "lag_56",
        "rolling_mean_7", "rolling_mean_28", "rolling_std_7", "rolling_std_28", "rolling_max_7", "rolling_min_7",
        "day_of_week", "day_of_month", "week_of_year", "month", "year", "quarter", "is_weekend", "is_month_start", "is_month_end",
        "is_us_holiday", "is_state_holiday", "days_to_next_holiday", "days_from_last_holiday",
        "snap_flag",
        "price_change_pct", "price_vs_cat_mean", "price_vs_dept_mean",
        "has_event", "event_type_encoded",
        "temperature_2m_mean", "precipitation_sum", "is_extreme_weather",
        "cpi_index", "cpi_yoy_change"
    ]

def get_prediction_rows(df: pl.DataFrame) -> pl.DataFrame:
    """Return only rows where target is null."""
    return df.filter(pl.col("target").is_null())

if __name__ == "__main__":
    from src.data_loader import load_m5
    import os
    print("Loading data...")
    df = load_m5(os.getenv("M5_DATA_DIR", "./data/m5"))
    print("Engineering features...")
    features = engineer_features(df)
    print(f"Shape: {features.shape}")
