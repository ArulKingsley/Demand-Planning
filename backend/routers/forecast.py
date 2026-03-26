from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException, Request
import pandas as pd
import polars as pl

from backend.runtime import ensure_master_df, load_models
from backend.schemas import ForecastPoint, ForecastRequest, ForecastResponse
from src.feature_engineer import engineer_features, get_feature_columns


router = APIRouter(prefix="/forecast", tags=["forecast"])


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
    
    if master is None:
        raise HTTPException(status_code=500, detail="Data layer not initialized.")

    # Lazy-load models if not yet loaded
    if context.get("lgbm_median") is None:
        load_models(context)

    # 1. Load context-resident models
    lgbm_median = context.get("lgbm_median")
    lgbm_low = context.get("lgbm_low")
    lgbm_high = context.get("lgbm_high")
    feature_cols = context.get("feature_columns")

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
            wrmsse_score=coverage_95 # Repurposed for confidence/coverage for now
        )

    # 2. Extract SKU history
    sku_data = master.filter((pl.col("item_id") == payload.item_id) & (pl.col("store_id") == payload.store_id))
    if len(sku_data) == 0:
        raise HTTPException(status_code=404, detail=f"SKU {payload.item_id} not found in store {payload.store_id}")

    sku_data = sku_data.sort("date")
    last_date = sku_data["date"].max()
    
    # 3. Engineer features to get the base feature row
    featured = engineer_features(sku_data)
    infer_row = featured.tail(1)
    
    if len(infer_row) == 0:
        raise HTTPException(status_code=400, detail="Insufficient history for feature engineering.")
        
    base_features = infer_row.select(feature_cols).to_pandas()
    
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

    # 6. Uncertainty Calibration (Level 1 Upgrade)
    # Calculate coverage: what % of last 28 days of historical actuals would have fallen in these bounds?
    # This is a proxy for how well "calibrated" the model uncertainty is.
    actuals = sku_data["units_sold"].tail(28).to_numpy()
    low_ref = min([p.lower_bound for p in points])
    high_ref = max([p.upper_bound for p in points])
    
    if len(actuals) > 0:
        in_bound = ((actuals >= low_ref) & (actuals <= high_ref)).sum()
        coverage_95 = float(in_bound / len(actuals))
    else:
        coverage_95 = 0.95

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
        wrmsse_score=coverage_95 # Repurposing WRMSSE for Coverage Metric (Confidence)
    )
