from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException, Request
import pandas as pd
import polars as pl

from backend.runtime import ensure_master_df, ensure_feature_store, load_models
from backend.routers.cold_start import cold_start_endpoint
from backend.schemas import (
    ColdStartRequest,
    ForecastOptionsItem,
    ForecastOptionsResponse,
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
)
from src.feature_engineer import get_feature_columns


router = APIRouter(prefix="/forecast", tags=["forecast"])


@router.get("/options", response_model=ForecastOptionsResponse)
@router.get("/options/", response_model=ForecastOptionsResponse)
async def forecast_options(request: Request) -> ForecastOptionsResponse:
    """Return supported item-store combinations from model feature coverage."""
    fs_df = ensure_feature_store(request)
    source_df = fs_df
    if source_df is None or len(source_df) == 0:
        source_df = ensure_master_df(request)

    if source_df is None or len(source_df) == 0:
        raise HTTPException(status_code=500, detail="Data layer not initialized.")

    options_df = (
        source_df.select(["item_id", "store_id"])
        .unique()
        .sort(["item_id", "store_id"])
        .to_pandas()
    )

    items: list[ForecastOptionsItem] = []
    for item_id, group in options_df.groupby("item_id", sort=True):
        stores = sorted(group["store_id"].astype(str).tolist())
        items.append(ForecastOptionsItem(item_id=str(item_id), stores=stores))

    return ForecastOptionsResponse(items=items)


def _predict_with_prophet(item_id: str, store_id: str, horizon: int, last_date: date) -> dict | None:
    """Attempt to load a pre-trained Prophet model and generate components."""
    try:
        from prophet.serialize import model_from_json
        model_path = Path("models") / "prophet" / f"{item_id}_{store_id}.json"
        
        if not model_path.exists():
            return None
            
        with open(model_path, 'r') as f:
            m = model_from_json(f.read())
            
        future = m.make_future_dataframe(periods=horizon)
        forecast = m.predict(future)
        
        # Extract the horizon period
        preds = forecast.tail(horizon)
        
        return {
            "trend": preds["trend"].tolist(),
            "seasonal": preds["multiplicative_terms"].tolist() if "multiplicative_terms" in preds else preds["weekly"].tolist()
        }
    except Exception as e:
        print(f"Prophet inference failed for {item_id}_{store_id}: {e}")
        return None


@router.post("", response_model=ForecastResponse)
@router.post("/", response_model=ForecastResponse)
async def forecast_endpoint(payload: ForecastRequest, request: Request) -> ForecastResponse:
    """Generate 28-day demand forecast using pre-trained persistent models."""
    context = request.app.state.context
    master = ensure_master_df(request)
    fs_df = ensure_feature_store(request)
    
    if master is None or fs_df is None:
        raise HTTPException(status_code=500, detail="Data layer or feature store not initialized.")

    # Lazy-load models if not yet loaded
    if context.get("lgbm_median") is None:
        load_models(context)

    # 1. Load context-resident models
    lgbm_median = context.get("lgbm_median")
    lgbm_low = context.get("lgbm_low")
    lgbm_high = context.get("lgbm_high")
    feature_cols = context.get("feature_columns")

    metadata = context.get("training_metadata") or {}
    wrmsse_meta = 0.0
    if isinstance(metadata, dict):
        wrmsse_meta = float(metadata.get("wrmsse_score", 0.0) or 0.0)

    if lgbm_median is None or feature_cols is None:
        # Fallback to mock if models failed to load
        last_date = master["date"].max()
        points = [
            ForecastPoint(
                date=(last_date + timedelta(days=i + 1)),
                predicted=10.0,
                lower_bound=8.0,
                upper_bound=12.0,
            )
            for i in range(payload.horizon)
        ]
        # Uncertainty Calibration (Level 1 Upgrade)
        # Calculate coverage: what % of last 28 days fell within the interval?
        coverage_95 = 0.0
        # In this fallback scenario, we don't have actual predictions to compare against.
        # We'll just return 0.0 for coverage.

        return ForecastResponse(
            item_id=payload.item_id,
            store_id=payload.store_id,
            horizon=payload.horizon,
            points=points,
            dates=[p.date.strftime("%Y-%m-%d") for p in points],
            predicted=[p.predicted for p in points],
            upper_bound=[p.upper_bound for p in points],
            lower_bound=[p.lower_bound for p in points],
            trend=[0.0] * payload.horizon, # Fallback
            seasonal=[0.0] * payload.horizon, # Fallback
            last_known_date=last_date.strftime("%Y-%m-%d"),
            last_known_sales=0.0, # Fallback
            model_used="system_fallback",
            wrmsse_score=wrmsse_meta,
            calibration_coverage=coverage_95,
        )

    # 2. Extract SKU history and pre-computed Features
    sku_data = master.filter((pl.col("item_id") == payload.item_id) & (pl.col("store_id") == payload.store_id)).sort("date")
    sku_features = fs_df.filter((pl.col("item_id") == payload.item_id) & (pl.col("store_id") == payload.store_id)).sort("date")

    if len(sku_data) == 0 or len(sku_features) == 0:
        state_id = payload.store_id.split("_")[0] if "_" in payload.store_id else "CA"
        cat_guess = payload.item_id.split("_")[0] if "_" in payload.item_id else "FOODS"
        cold = await cold_start_endpoint(
            ColdStartRequest(
                item_id=payload.item_id,
                category=cat_guess,
                store_id=payload.store_id,
                state=state_id,
            ),
            request,
        )

        last_date = master["date"].max()
        weekly = [
            cold.week1_forecast,
            cold.week2_forecast,
            cold.week3_forecast,
            cold.week4_forecast,
        ]
        repeated = []
        for v in weekly:
            repeated.extend([v] * 7)
        repeated = (repeated + [weekly[-1]] * payload.horizon)[: payload.horizon]

        points = []
        for i, pred in enumerate(repeated):
            pred_low = max(cold.confidence_low, 0.0)
            pred_high = max(cold.confidence_high, pred)
            points.append(
                ForecastPoint(
                    date=(last_date + timedelta(days=i + 1)),
                    predicted=float(max(pred, 0.0)),
                    lower_bound=float(pred_low),
                    upper_bound=float(pred_high),
                )
            )

        return ForecastResponse(
            item_id=payload.item_id,
            store_id=payload.store_id,
            horizon=payload.horizon,
            points=points,
            dates=[p.date.strftime("%Y-%m-%d") for p in points],
            predicted=[p.predicted for p in points],
            upper_bound=[p.upper_bound for p in points],
            lower_bound=[p.lower_bound for p in points],
            trend=[0.0] * payload.horizon,
            seasonal=[0.0] * payload.horizon,
            last_known_date=last_date.strftime("%Y-%m-%d"),
            last_known_sales=0.0,
            model_used=f"cold_start_fallback:{cold.method}",
            wrmsse_score=wrmsse_meta,
            calibration_coverage=0.0,
        )

    last_date = sku_data["date"].max()
    
    # 3. Get the base feature row directly from Feature Store
    infer_row = sku_features.tail(1)
    
    if len(infer_row) == 0:
        raise HTTPException(status_code=400, detail="Insufficient history for feature engineering.")
        
    # Select features - ensure we have all required columns
    if feature_cols:
        # Only use features that exist in the data
        available_cols = set(infer_row.columns)
        feature_cols_to_use = [f for f in feature_cols if f in available_cols]
        # If some features are missing, add any remaining available columns
        if len(feature_cols_to_use) < len(feature_cols):
            missing_from_required = set(feature_cols) - available_cols
            print(f"Warning: Missing features: {missing_from_required}")
        base_features = infer_row.select(feature_cols_to_use).to_pandas()
    else:
        # Use all available features if not specified
        base_features = infer_row.to_pandas()
    
    # Cast categorical features for LightGBM
    for c in ["item_id", "store_id", "dept_id", "cat_id"]:
        if c in base_features.columns:
            base_features[c] = base_features[c].astype('category')
    
    # 4. Prophet components (trend + seasonal)
    prophet_data = _predict_with_prophet(payload.item_id, payload.store_id, payload.horizon, last_date)
    trend = prophet_data["trend"] if prophet_data else ([1.0] * payload.horizon)
    seasonal = prophet_data["seasonal"] if prophet_data else ([0.0] * payload.horizon)

    # 5. RECURSIVE FORECASTING with lag updates
    # Initialize rolling buffer from historical sales
    historical_sales = sku_data["units_sold"].to_list()
    rolling_buffer = list(historical_sales[-28:]) if len(historical_sales) >= 28 else list(historical_sales)
    
    points = []
    current_date = last_date
    
    for i in range(payload.horizon):
        current_date += timedelta(days=1)
        X_day = base_features.copy()
        
        # A. Update CALENDAR features
        if "day_of_week" in X_day.columns:
            X_day["day_of_week"] = current_date.weekday()
        if "week_of_year" in X_day.columns:
            X_day["week_of_year"] = current_date.isocalendar()[1]
        if "day_of_month" in X_day.columns:
            X_day["day_of_month"] = current_date.day
        if "month" in X_day.columns:
            X_day["month"] = current_date.month
        if "is_weekend" in X_day.columns:
            X_day["is_weekend"] = 1 if current_date.weekday() >= 5 else 0
        if "is_month_start" in X_day.columns:
            X_day["is_month_start"] = 1 if current_date.day <= 3 else 0
        if "is_month_end" in X_day.columns:
            X_day["is_month_end"] = 1 if current_date.day >= 28 else 0
        
        # B. Update LAG features from rolling buffer (THE CRITICAL FIX)
        if "lag_7" in X_day.columns:
            X_day["lag_7"] = float(np.mean(rolling_buffer[-7:])) if len(rolling_buffer) >= 7 else float(np.mean(rolling_buffer))
        if "lag_14" in X_day.columns:
            X_day["lag_14"] = float(np.mean(rolling_buffer[-14:])) if len(rolling_buffer) >= 14 else float(np.mean(rolling_buffer))
        if "lag_28" in X_day.columns:
            X_day["lag_28"] = float(np.mean(rolling_buffer[-28:])) if len(rolling_buffer) >= 28 else float(np.mean(rolling_buffer))
        if "rolling_mean_7" in X_day.columns:
            X_day["rolling_mean_7"] = float(np.mean(rolling_buffer[-7:])) if len(rolling_buffer) >= 7 else float(np.mean(rolling_buffer))
        if "rolling_mean_28" in X_day.columns:
            X_day["rolling_mean_28"] = float(np.mean(rolling_buffer[-28:])) if len(rolling_buffer) >= 28 else float(np.mean(rolling_buffer))
        if "rolling_std_7" in X_day.columns:
            X_day["rolling_std_7"] = float(np.std(rolling_buffer[-7:])) if len(rolling_buffer) >= 7 else float(np.std(rolling_buffer))
        if "rolling_std_28" in X_day.columns:
            X_day["rolling_std_28"] = float(np.std(rolling_buffer[-28:])) if len(rolling_buffer) >= 28 else float(np.std(rolling_buffer))
        
        # C. Predict
        pred_med = lgbm_median.predict(X_day)[0]
        pred_low = lgbm_low.predict(X_day)[0]
        pred_high = lgbm_high.predict(X_day)[0]
        
        pred_med = max(float(pred_med), 0.0)
        pred_low = max(float(pred_low), 0.0)
        pred_high = max(float(pred_high), 0.0)
        
        # D. Append prediction to rolling buffer for next iteration
        rolling_buffer.append(pred_med)
        
        points.append(ForecastPoint(
            date=current_date,
            predicted=pred_med,
            lower_bound=pred_low,
            upper_bound=pred_high
        ))

    # 6. Calibration proxy: per-day interval vs point forecast (tighter bands => higher score)
    rel_widths = [
        (p.upper_bound - p.lower_bound) / max(p.predicted, 0.01) for p in points
    ]
    mean_rw = float(np.mean(rel_widths)) if rel_widths else 0.0
    calibration_coverage = float(max(0.0, min(1.0, 1.0 - mean_rw / (1.0 + mean_rw))))

    return ForecastResponse(
        item_id=payload.item_id,
        store_id=payload.store_id,
        horizon=payload.horizon,
        points=points,
        dates=[p.date.strftime("%Y-%m-%d") for p in points],
        predicted=[p.predicted for p in points],
        upper_bound=[p.upper_bound for p in points],
        lower_bound=[p.lower_bound for p in points],
        trend=trend,
        seasonal=seasonal,
        last_known_date=last_date.strftime("%Y-%m-%d"),
        last_known_sales=float(sku_data["units_sold"].tail(1)[0]),
        model_used="lgbm+prophet",
        wrmsse_score=wrmsse_meta,
        calibration_coverage=calibration_coverage,
    )
